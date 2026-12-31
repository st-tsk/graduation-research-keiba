"""Fallback for no_valid_event using original phase scoring, with no crossing requirement.
Reuses original mask refinement and luminance implementation; writes to a new folder.
Closest poses remain provisional, never labelled true temporal midstance.
"""
import argparse, json, math, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

def closest_samples(raw,boxes,names,direction,side,frame_size,fps,stride):
    """Order real observed frame candidates by old score without requiring crossing.
    First pass uses original confidence and geometry thresholds; next keeps finite
    evidence and visible bbox, penalizes violations instead of inventing landmarks.
    """
    ix=lambda key:names.index(key)
    p=raw[:,ix("back_"+side+"_paw")];s=raw[:,ix("back_"+side+"_thai")]
    a=raw[:,ix("back_base")];b=raw[:,ix("back_end")]
    knee=raw[:,ix("back_"+side+"_knee"),:2]
    legs=raw[:,[ix(k) for k in ("front_left_paw","front_right_paw","back_left_paw","back_right_paw")]]
    axis=b[:,:2]-a[:,:2];L=np.linalg.norm(axis,axis=1)
    with np.errstate(invalid="ignore",divide="ignore"):
        u=direction*(p[:,0]-s[:,0])/L; yrel=(p[:,1]-s[:,1])/L
        # Missing paw evidence is not replaced with a fictitious ground location.
        ground=np.max(np.where(legs[:,:,2]>=.22,legs[:,:,1],-np.inf),axis=1)
        gap=np.maximum(0,ground-p[:,1])/L
        tilt=np.abs(np.degrees(np.arctan2(axis[:,1],direction*axis[:,0])))
    conf=np.minimum.reduce([p[:,2],s[:,2],a[:,2],b[:,2]])
    width,height=frame_size
    finite=np.isfinite(np.column_stack((u,yrel,gap,tilt,conf,L,boxes))).all(axis=1)&np.isfinite(ground)
    finite&=np.isfinite(knee).all(axis=1)&(knee[:,0]>=0)&(knee[:,0]<width)&(knee[:,1]>=0)&(knee[:,1]<height)
    finite&=(L>0)&(axis[:,0]*direction>0)&(boxes[:,2]>0)&(boxes[:,3]>0)
    finite&=(boxes[:,0]>5)&(boxes[:,1]>5)&(boxes[:,0]+boxes[:,2]<width-5)&(boxes[:,1]+boxes[:,3]<height-5)
    good=finite&(conf>=.23)&(L>.26*boxes[:,2])&(tilt<23)&(yrel>.30)&(gap<.20)
    # Original phase score, then penalty for violating original geometric thresholds.
    score=np.abs(u)+1.4*gap+.12*(1-conf)+.02*tilt/23
    score+=np.maximum(0,.30-yrel)+np.maximum(0,.26-L/np.maximum(boxes[:,2],1))+np.maximum(0,tilt-23)/23
    indices=sorted(np.flatnonzero(finite),key=lambda k:(not good[k],score[k]))
    return [dict(sample=int(k),frame=int(k*stride),time_sec=float(k*stride/fps),u=float(u[k]),sm=float(u[k]),gap=float(gap[k]),conf=float(conf[k]),advance=0.,score=float(score[k]),closest_pose=True,original_geometry_pass=bool(good[k])) for k in indices]

def extract(legacy,source,old,out):
    if out.exists():
        if (out/"closest_status.json").is_file():return
        raise ValueError("Incomplete fallback folder; inspect rather than overwrite")
    source_script=legacy/"paddock_gpu_pipeline/phase/run_phase.py"
    code=source_script.read_text()
    before="for r in results['midstance'][:3]:"
    after="""from src.keiba_research.closest_phase import closest_samples
 ordered=closest_samples(raw,boxes,names,direction,side,(width,height),fps,args.stride)
 for r in ordered[:12]:"""
    if code.count(before)!=1:raise ValueError("Legacy script mismatch")
    code=code.replace(before,after).replace("'reference_event':'camera-facing hind hoof passing below upper-leg landmark, forward to backward'","'reference_event':'closest observed pose; crossing not confirmed'")
    # Leave the original segmentation, mask refinement and combined score unchanged.
    code=code.replace("rr.sort(key=lambda r:r['combined_score'])","rr.sort(key=lambda r:(not r.get('original_geometry_pass',False),r['combined_score']))")
    if "closest observed pose" not in code:raise ValueError("Missing provenance label")
    meta=json.loads((old/"source.json").read_text())
    status=json.loads((old/"status.json").read_text())
    phase=out/"phase"
    import os
    env=dict(os.environ)
    base=str(source_script.parent)
    env["PYTHONPATH"]=os.pathsep.join([base,str(Path(__file__).resolve().parents[2]),env.get("PYTHONPATH","")])
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"run_closest.py";p.write_text(code)
        subprocess.run([sys.executable,str(p),"--video",str(source),"--cache",str(old/"phase_cache.npz"),"--out",str(phase),"--stride","3","--direction",status["direction"]],check=True,env=env)
    selection=json.loads((phase/"selection.json").read_text())
    if not selection["accepted"]:raise RuntimeError("No real visible closest-pose frame could be segmented")
    k=int(selection["best"]["frame"])
    with np.load(old/"phase_cache.npz",allow_pickle=False) as z:
        names=list(z["names"]);raw=z["raw"]
        length=float(np.linalg.norm(raw[k,names.index("back_end"),:2]-raw[k,names.index("back_base"),:2]))
    if not math.isfinite(length) or length<=0:raise ValueError("Body length not observed")
    subprocess.run([sys.executable,str(legacy/"paddock_gpu_pipeline/local_luminance.py"),"--original",str(phase/"selected/original.png"),"--mask",str(phase/"selected/mask.png"),"--body-length-px",str(length),"--out",str(out/"luminance")],check=True)
    (out/"closest_status.json").write_text(json.dumps({"method":"closest_original_pose_score_no_crossing","frame":k,"selected":selection["best"],"source_sha256":meta["sha256"],"warning":"Approximate posture, not a verified crossing. Actual frame, same mask and luminance; visual review required."},ensure_ascii=False,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("legacy","source","old","out"):p.add_argument("--"+a,type=Path,required=True)
    a=p.parse_args();extract(a.legacy,a.source,a.old,a.out)
