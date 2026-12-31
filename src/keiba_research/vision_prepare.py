"""CPU/GPU, no Gemini, per-horse durable visual data preparation."""
import argparse, hashlib, json, os, shutil, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from .core import ROOT, KEY, write_json
from .gpu_batch import module_at, sha
from .closest_phase import extract, closest_samples

REQUIRED=("Fixed35_coordinates.npz","Fixed35_markers.mp4","limb_quality.json",
          "phase/selected/original.png","phase/selected/mask.png","phase/selected/outline.png",
          "luminance/local_relative_luminance.png","luminance/local_relative_luminance.npy")

def rank_visible(raw, boxes, size, stride=3):
    """Use observed evidence only; always include the midpoint as last resort."""
    w,h=size;n=len(raw)
    if n<1:raise ValueError("No frame")
    mid=n//2
    def key(i):
        b=boxes[i];valid=np.isfinite(b).all() and b[2]>0 and b[3]>0
        if valid:
            x,y,bw,bh=b
            cover=max(0,min(w,x+bw)-max(0,x))*max(0,min(h,y+bh)-max(0,y))/(bw*bh)
            size_frac=min(1,bw*bh/(w*h))
        else:cover=size_frac=0.
        pts=raw[i];ok=np.isfinite(pts).all(axis=1)&(pts[:,2]>=.23)
        return (-int(valid),-cover,-int(ok.sum()),-size_frac,abs(i-mid),i)
    return sorted(set(range(0,n,stride))|{mid},key=key)

def recovered_cache(old, work):
    """Original raw predictions were retained inside Gplus even after compaction."""
    p=old/"phase_cache.npz"
    if p.is_file():return old
    with np.load(old/"Gplus_coordinates.npz",allow_pickle=False) as z:
        vals={k:z[k] for k in ("names","raw","boxes","source_sha256")}
    work.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(work/"phase_cache.npz",**vals)
    for name in ("source.json","status.json"):
        shutil.copy2(old/name,work/name)
    return work

def general_frame(legacy,source,cache_dir,out):
    """If no comparable pose can be segmented, select a real visible still.
    No mask is invented. If segmentation cannot be done, preserve the selected
    real image and return its failure status.
    """
    import cv2
    contour=module_at("legacy_single_contour",legacy/"paddock_gpu_pipeline/phase/extract_contour.py")
    lumi=module_at("legacy_single_lumi",legacy/"paddock_gpu_pipeline/local_luminance.py")
    m=json.loads((cache_dir/"source.json").read_text())
    with np.load(cache_dir/"phase_cache.npz",allow_pickle=False) as z:
        raw=z["raw"];boxes=z["boxes"];names=list(z["names"])
    assert len(raw)==m["frames"]
    cap=cv2.VideoCapture(str(source))
    selected=out/"phase/selected";selected.mkdir(parents=True,exist_ok=True)
    candidates=rank_visible(raw,boxes,(m["width"],m["height"]))
    first=None;attempts=[]
    try:
        # Bounded segmentation attempts on different actual frames. If all
        # fail, keep best readable frame regardless of pose.
        for i in candidates:
            cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,img=cap.read()
            if not ok:continue
            if first is None:
                first=(i,img.copy())
                if not cv2.imwrite(str(selected/"original.png"),img):raise IOError("Cannot save selected frame")
            b=boxes[i];box=b if np.isfinite(b).all() and np.all(b[2:]>0) else None
            try:
                guide,meta=contour.auto_guide(img,box)
                mask=contour.refine(img,guide)
                if not mask.any():raise ValueError("empty refined mask")
            except (ValueError,RuntimeError) as ex:
                # Model setup failures should not be treated as a mere no-horse frame.
                if isinstance(ex,RuntimeError) and "No horse instance" not in str(ex):raise
                attempts.append({"frame":int(i),"result":str(ex)})
                if len(attempts)>=12:break
                continue
            contour.export(img,mask,selected)
            a,b=(names.index(k) for k in ("back_base","back_end"))
            length=float(np.linalg.norm(raw[i,a,:2]-raw[i,b,:2]))
            scale_source="selected_frame_observed_back_axis"
            if not np.isfinite(length) or length<=0:
                lens=np.linalg.norm(raw[:,a,:2]-raw[:,b,:2],axis=1)
                valid=np.isfinite(lens)&(lens>0)&(raw[:,a,2]>=.23)&(raw[:,b,2]>=.23)
                length=float(np.median(lens[valid])) if valid.any() else np.nan
                scale_source="median_observed_back_axis_other_frames"
            if np.isfinite(length) and length>0:
                lumi.export(selected/"original.png",selected/"mask.png",length,out/"luminance")
            result={"selection":"visible_frame_no_common_pose","frame":int(i),"time_sec":i/float(m["fps"]),
                    "source_sha256":m["sha256"],"mask_candidate":True,"luminance":bool(np.isfinite(length) and length>0),
                    "body_scale_source":scale_source,"segmentation":meta,"attempts":attempts,"requires_review":True}
            write_json(out/"frame_selection.json",result);return result
        if first is None:raise RuntimeError("No readable source video frame")
        i,img=first
        if not cv2.imwrite(str(selected/"original.png"),img):raise IOError("Cannot save selected frame")
        result={"selection":"visible_frame_no_common_pose","frame":int(i),"time_sec":i/float(m["fps"]),
                "source_sha256":m["sha256"],"mask_candidate":False,"luminance":False,"attempts":attempts,"requires_review":True}
        write_json(out/"frame_selection.json",result);return result
    finally:cap.release()

def prepare_one(legacy,old,dest,marker,source_provider):
    meta=json.loads((old/"source.json").read_text())
    if dest.exists():
        status=json.loads((dest/"vision_status.json").read_text())
        if status["source_sha256"]!=meta["sha256"] or status["old_coordinates_sha256"]!=sha(old/"Gplus_coordinates.npz"):
            raise ValueError("Existing output provenance mismatch")
        if status["complete"] and not all((dest/k).is_file() for k in REQUIRED):raise ValueError("Incomplete saved visual data")
        return status
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".visual-",dir=dest.parent) as td:
        work=Path(td);fixed=work/"fixed"
        marker.process(old,fixed)
        # Keep fixed output as main per-horse data directory.
        if not all((old/k).is_file() for k in REQUIRED[3:]):
            with source_provider(work) as source:
                if sha(source)!=meta["sha256"]:raise ValueError("Source hash differs from prior extraction")
                cache=recovered_cache(old,work/"recovered_cache")
                near=work/"nearest"
                with np.load(cache/"phase_cache.npz",allow_pickle=False) as z:
                    names=list(z["names"]);raw=z["raw"][::3];boxes=z["boxes"][::3]
                direction=json.loads((cache/"status.json").read_text())["direction"]
                candidates=closest_samples(raw,boxes,names,1 if direction=="left" else -1,direction,(meta["width"],meta["height"]),float(meta["fps"]),3)
                try:
                    if not candidates:raise RuntimeError("No real visible closest-pose frame could be segmented")
                    extract(legacy,source,cache,near)
                except RuntimeError as e:
                    if str(e)!="No real visible closest-pose frame could be segmented":raise
                    row=general_frame(legacy,source,cache, fixed)
                else:
                    shutil.copytree(near/"phase/selected",fixed/"phase/selected")
                    shutil.copytree(near/"luminance",fixed/"luminance")
                    q=json.loads((near/"closest_status.json").read_text())
                    row={"selection":"closest_pose_no_crossing","frame":q["frame"],
                         "source_sha256":meta["sha256"],"mask_candidate":True,"luminance":True,"requires_review":True,
                         "detail":q}
        else:
            shutil.copytree(old/"phase/selected",fixed/"phase/selected")
            shutil.copytree(old/"luminance",fixed/"luminance")
            q=json.loads((old/"status.json").read_text())
            row={"selection":"common_pose_reused","frame":q["selected_frame"],
                 "source_sha256":meta["sha256"],"mask_candidate":True,"luminance":True,"requires_review":True}
        row.update({"old_coordinates_sha256":sha(old/"Gplus_coordinates.npz"),
                    "marker_count":35,"complete":all((fixed/k).is_file() for k in REQUIRED)})
        write_json(fixed/"vision_status.json",row)
        fixed.rename(dest)
        return row

def main():
    from contextlib import contextmanager
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old-results",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=ROOT/"private_data/manifest_235.csv")
    p.add_argument("--legacy",type=Path,default=ROOT/"private_data/legacy")
    p.add_argument("--token",type=Path)
    p.add_argument("--video-dir",type=Path,help="Local folder containing exact original MP4 names")
    p.add_argument("--limit",type=int)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a=p.parse_args()
    os.environ["PADDOCK_DEVICE"]=a.device
    if a.device=="cpu":os.environ["CUDA_VISIBLE_DEVICES"]=""
    print("Vision device:",a.device,flush=True)
    if a.out.resolve().is_relative_to(a.old_results.resolve()):p.error("Separate output directory required")
    d=pd.read_csv(a.manifest,dtype={k:str for k in KEY})
    if d.duplicated(KEY).any():p.error("Duplicate keys")
    marker=module_at("legacy_fixed35",a.legacy/"marker_v3_package/marker_v3.py")
    service=drive=folders=None
    @contextmanager
    def provider(row,work):
        nonlocal service,drive,folders
        if a.video_dir:
            matches=list(a.video_dir.rglob(row["original_filename"]))
            if len(matches)!=1:raise FileNotFoundError("Exactly one matching local original required")
            yield matches[0];return
        if not a.token or not a.token.is_file():raise FileNotFoundError("Need --token or --video-dir for missing pose")
        if service is None:
            import re
            drive=module_at("legacy_drive_visual",a.legacy/"paddock_gpu_pipeline/batch_drive.py")
            service=drive.authenticate(a.legacy/"credentials.json",a.token)
            folders=drive.race_folders(service,re.search(r"folders/([A-Za-z0-9_-]+)",drive.DEFAULT_URL).group(1))
        src=work/"source.mp4"
        info=drive.metadata(service,row["drive_file_id"]);drive.check_video(row,info,folders)
        drive.download(service,row,info,src);yield src
    report=[];attempted=0
    a.out.mkdir(parents=True,exist_ok=True)
    for r in d.to_dict("records"):
        key={k:r[k] for k in KEY};rid,hid=key.values()
        old=a.old_results/rid/hid;dst=a.out/rid/hid
        if not (old/"Gplus_coordinates.npz").is_file():
            report.append({**key,"complete":False,"selection":"missing_Gplus"});continue
        if not dst.exists():
            if a.limit is not None and attempted>=a.limit:
                report.append({**key,"complete":False,"selection":"not_attempted"});continue
            attempted+=1
        try:
            result=prepare_one(a.legacy,old,dst,marker,lambda work:provider(r,work))
            result={**key,**result}
        except Exception as e:
            result={**key,"complete":False,"selection":"error","error":str(e)}
        report.append(result);print(json.dumps(result,ensure_ascii=False),flush=True)
    write_json(a.out/"vision_audit.json",{"expected":len(d),"complete":sum(bool(r["complete"]) for r in report),"rows":report,"api_calls":0})
    print("Completed:",sum(bool(r["complete"]) for r in report),"/",len(d))
if __name__=="__main__":main()
