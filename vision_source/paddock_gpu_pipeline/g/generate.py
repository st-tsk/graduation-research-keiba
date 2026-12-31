"""CPU-only quadruped pose video: official nodes with a fixed anatomical graph on black."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path
from fractions import Fraction
import numpy as np

MODEL = "superanimal_quadruped"
# Do not silently change the IDs even if a future DLC release changes ordering.
NAMES = (
    "nose", "upper_jaw", "lower_jaw", "mouth_end_right", "mouth_end_left",
    "right_eye", "right_earbase", "right_earend", "right_antler_base", "right_antler_end",
    "left_eye", "left_earbase", "left_earend", "left_antler_base", "left_antler_end",
    "neck_base", "neck_end", "throat_base", "throat_end",
    "back_base", "back_end", "back_middle", "tail_base", "tail_end",
    "front_left_thai", "front_left_knee", "front_left_paw",
    "front_right_thai", "front_right_knee", "front_right_paw",
    "back_left_paw", "back_left_thai", "back_right_thai",
    "back_left_knee", "back_right_knee", "back_right_paw",
    "belly_bottom", "body_middle_right", "body_middle_left",
)
# SuperAnimal 3.0.2 project config has an empty skeleton. Define an explicit
# deterministic graph based on the official names, editable here as a single schema.
EDGES = (
    ("nose", "upper_jaw"), ("nose", "lower_jaw"),
    ("upper_jaw", "mouth_end_right"), ("upper_jaw", "mouth_end_left"),
    ("lower_jaw", "mouth_end_right"), ("lower_jaw", "mouth_end_left"),
    ("mouth_end_right", "right_eye"), ("mouth_end_left", "left_eye"),
    ("right_eye", "right_earbase"), ("left_eye", "left_earbase"),
    ("right_earbase", "right_earend"), ("left_earbase", "left_earend"),
    ("right_earbase", "right_antler_base"), ("left_earbase", "left_antler_base"),
    ("right_antler_base", "right_antler_end"), ("left_antler_base", "left_antler_end"),
    ("right_eye", "neck_base"), ("left_eye", "neck_base"),
    ("lower_jaw", "throat_base"), ("throat_base", "throat_end"),
    ("neck_base", "neck_end"), ("throat_end", "neck_end"),
    ("neck_end", "back_base"), ("back_base", "back_middle"), ("back_middle", "back_end"),
    ("back_end", "tail_base"), ("tail_base", "tail_end"),
    ("back_base", "front_left_thai"), ("back_base", "front_right_thai"),
    ("front_left_thai", "front_left_knee"), ("front_left_knee", "front_left_paw"),
    ("front_right_thai", "front_right_knee"), ("front_right_knee", "front_right_paw"),
    ("back_end", "back_left_thai"), ("back_end", "back_right_thai"),
    ("back_left_thai", "back_left_knee"), ("back_left_knee", "back_left_paw"),
    ("back_right_thai", "back_right_knee"), ("back_right_knee", "back_right_paw"),
    ("front_left_thai", "body_middle_left"), ("body_middle_left", "back_left_thai"),
    ("front_right_thai", "body_middle_right"), ("body_middle_right", "back_right_thai"),
    ("body_middle_left", "belly_bottom"), ("body_middle_right", "belly_bottom"),
)
# BGR colors, fixed by anatomical group and side.
def color(name):
    if "antler" in name: return (140,140,140)
    if name.startswith(("front_", "back_left_", "back_right_")):
        return (92,207,46) if "left_" in name else (100,80,245)
    if name.startswith(("neck_", "throat_")): return (240,123,165)
    if name.startswith(("tail_",)): return (40,175,245)
    if name.startswith(("back_", "belly_", "body_")): return (235,209,35)
    return (40,186,255)

def probe(path):
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
        "-show_entries","stream=width,height,avg_frame_rate,r_frame_rate,nb_read_frames:stream_side_data=rotation",
        "-of","json",str(path)],text=True))["streams"][0]
    if any(int(d.get("rotation",0))%360 for d in info.get("side_data_list",[])):
        raise ValueError("回転メタデータを持つ動画は、先に画素の回転を適用してください。")
    rate=Fraction(info["avg_frame_rate"])
    if rate<=0: rate=Fraction(info["r_frame_rate"])
    count=int(info["nb_read_frames"])
    if count<1 or rate<=0: raise ValueError("FPSまたはフレーム数が不明です。")
    return (int(info["width"]),int(info["height"]),rate,count)

def default_schema():
    from deeplabcut.modelzoo.utils import get_super_animal_project_cfg
    cfg=get_super_animal_project_cfg(MODEL)
    names=list(cfg["bodyparts"])
    if len(names)!=39 or set(names)!=set(NAMES):
        raise RuntimeError("公式モデルの39部位定義が想定と違います。バージョンを確認してください。")
    edges=tuple((NAMES.index(a),NAMES.index(b)) for a,b in EDGES)
    return edges

class Inference:
    """Horse-only object detector + official SuperAnimal pose runner."""
    def __init__(self, model, threads, horse_score):
        device=os.environ.get("PADDOCK_DEVICE","cuda")
        os.environ.setdefault("HF_HUB_DISABLE_XET","1")
        import torch
        from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
        from deeplabcut.pose_estimation_pytorch.modelzoo.inference_helpers import create_superanimal_inference_runners
        torch.set_num_threads(threads)
        self.torch=torch
        if device not in ("cpu","cuda"):raise ValueError("PADDOCK_DEVICE must be cpu or cuda")
        if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable; no automatic CPU fallback")
        self.device=torch.device(device)
        self.pose,unused,config=create_superanimal_inference_runners(
            superanimal_name=MODEL, model_name=model, detector_name="ssdlite",
            max_individuals=1, batch_size=1, detector_batch_size=1, device=device)
        actual=list(config["metadata"]["bodyparts"])
        if len(actual)!=39 or set(actual)!=set(NAMES):
            raise RuntimeError("モデルの39部位が既定のスキーマと一致しません。")
        self.order=[actual.index(n) for n in NAMES]
        self.edges=default_schema()
        weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.detector=ssdlite320_mobilenet_v3_large(weights=weights).to(self.device).eval()
        self.horse_id=weights.meta["categories"].index("horse")
        self.horse_score=horse_score
        self.last_bbox=None
        print(f"{self.device} / {model} / {len(NAMES)}点 / {len(self.edges)}接続",flush=True)

    def __call__(self, rgb):
        # Always return exactly 39 rows; unknown coordinates are NaN, never invented.
        points=np.full((39,3),np.nan,dtype=np.float32)
        self.last_bbox=None
        with self.torch.inference_mode():
            image=self.torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1).to(self.device,dtype=self.torch.float32)/255.
            p=self.detector([image])[0]
            keep=(p["labels"]==self.horse_id)&(p["scores"]>=self.horse_score)
            boxes=p["boxes"][keep].cpu().numpy().copy()
            scores=p["scores"][keep].cpu().numpy()
            if not len(boxes): return points
            boxes[:,2:] -= boxes[:,:2]
            areas=boxes[:,2]*boxes[:,3]
            choose=np.flatnonzero((areas>0)&(areas>=.65*areas.max()))
            if not len(choose): return points
            j=choose[np.argmax(scores[choose])]
            self.last_bbox=boxes[j].copy()
            pred=self.pose.inference([(rgb,{"bboxes":boxes[j:j+1],"bbox_scores":scores[j:j+1]})])
            if not pred: return points
            bodyparts=pred[0]["bodyparts"]
            if self.torch.is_tensor(bodyparts):bodyparts=bodyparts.detach().cpu().numpy()
            a=np.asarray(bodyparts)
            if a.ndim!=3 or a.shape[1]!=39 or a.shape[2]<3:
                raise RuntimeError(f"Unexpected pose output: {a.shape}")
            if a.shape[0]:
                points[:]=a[0,self.order,:3]
        return points

def draw(points, edges, width, height, radius=5, thickness=2, confidence=.3):
    import cv2
    if points.shape!=(39,3): raise ValueError("39点の座標が必要です")
    frame=np.zeros((height,width,3),np.uint8)
    valid=np.isfinite(points).all(axis=1)&(points[:,0]>=0)&(points[:,0]<width)&(points[:,1]>=0)&(points[:,1]<height)&(points[:,2]>=0)
    xy=np.zeros((39,2),int)
    xy[valid]=np.round(points[valid,:2]).astype(int)
    # Preserve all finite coordinate predictions; uncertain points are dim.
    certainty=valid & (points[:,2]>=confidence)
    certainty &= np.array(["antler" not in name for name in NAMES])
    for a,b in edges:
        if valid[a] and valid[b]:
            c=(195,195,195) if certainty[a] and certainty[b] else (58,58,58)
            cv2.line(frame,tuple(xy[a]),tuple(xy[b]),c,thickness,cv2.LINE_AA)
    for i,name in enumerate(NAMES):
        if not valid[i]: continue
        c=color(name)
        if not certainty[i]: c=tuple(max(22,int(v*.38)) for v in c)
        cv2.circle(frame,tuple(xy[i]),radius,c,-1 if certainty[i] else 1,cv2.LINE_AA)
    return frame,int(valid.sum()),int(certainty.sum())

def generate(source,output,infer,*, radius=5, thickness=2, confidence=.3, overwrite=False):
    import cv2
    source,output=Path(source).resolve(),Path(output).resolve()
    if source==output or output.suffix.lower()!=".mp4": raise ValueError("入力とは別のMP4を指定してください。")
    if output.exists() and not overwrite: raise FileExistsError(f"既に存在します: {output}")
    w,h,fps,count=probe(source)
    output.parent.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(source))
    if not cap.isOpened(): raise RuntimeError(f"動画を開けません: {source}")
    done=visible=confident=blank=0
    start=time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix=".skeleton_",dir=output.parent) as td:
            temp=Path(td)/"out.mp4"
            cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s",f"{w}x{h}","-r",str(fps),
                "-i","pipe:0","-an","-vf","pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black",
                "-c:v","libx264","-crf","16","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(temp)]
            with tempfile.TemporaryFile() as err:
                proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=err)
                try:
                    while True:
                        ok,frame=cap.read()
                        if not ok: break
                        if frame.shape[:2]!=(h,w): raise RuntimeError("元動画の解像度が一致しません。")
                        pts=infer(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                        out,v,c=draw(pts,infer.edges,w,h,radius,thickness,confidence)
                        proc.stdin.write(out.tobytes())
                        done+=1;visible+=v;confident+=c;blank+=v==0
                        if done==1 or done%30==0: print(f"{done}/{count} frame, {done/max(time.monotonic()-start,.001):.1f} fps",flush=True)
                    proc.stdin.close()
                    if proc.wait(): 
                        err.seek(0); raise RuntimeError(err.read().decode(errors="replace"))
                finally:
                    if not proc.stdin.closed: proc.stdin.close()
                    if proc.poll() is None: proc.terminate(); proc.wait()
            if done!=count or probe(temp)[3]!=count or probe(temp)[2]!=fps:
                raise RuntimeError(f"出力フレーム/FPSが不一致: {done} vs {count}")
            if not visible: raise RuntimeError("全フレーム未検出のため出力しません。")
            os.replace(temp,output)
    finally:
        cap.release()
    stats={"frames":done,"fixed_keypoints":39,"edges":len(infer.edges),"mean_visible":visible/done,
           "mean_confident_non_antler":confident/done,"blank_frames":blank,"elapsed_sec":round(time.monotonic()-start,2)}
    print(json.dumps(stats,ensure_ascii=False),flush=True)
    return stats

def main():
    p=argparse.ArgumentParser(description="SuperAnimal-Quadruped CPU / 39点＋固定骨格線")
    p.add_argument("input",type=Path);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model",choices=["rtmpose_s","hrnet_w32"],default="rtmpose_s")
    p.add_argument("--threads",type=int,default=min(4,os.cpu_count() or 1))
    p.add_argument("--radius",type=int,default=5)
    p.add_argument("--line-width",type=int,default=2)
    p.add_argument("--confidence",type=float,default=.3)
    p.add_argument("--horse-score",type=float,default=.2)
    p.add_argument("--overwrite",action="store_true")
    a=p.parse_args()
    if not (a.threads>=1 and a.radius>=1 and a.line_width>=1 and 0<=a.confidence<=1 and 0<=a.horse_score<=1):
        p.error("設定の範囲が不正です")
    infer=Inference(a.model,a.threads,a.horse_score)
    kw=dict(radius=a.radius,thickness=a.line_width,confidence=a.confidence,overwrite=a.overwrite)
    if a.input.is_dir():
        base=a.input.resolve(); dest=a.output.resolve()
        if base==dest or dest.is_relative_to(base):p.error("出力フォルダは入力フォルダの外にしてください。")
        files=[q for q in sorted(base.rglob("*")) if q.is_file() and q.suffix.lower() in {".mp4",".mov",".avi",".mkv",".m4v"}]
        if not files:p.error("動画がありません")
        targets=[dest/q.relative_to(base).parent/(q.stem+"_skeleton.mp4") for q in files]
        if len(set(targets))!=len(targets):p.error("出力名が重複します。ファイル名を区別してください。")
        errors=0
        for q,target in zip(files,targets):
            if target.exists() and not a.overwrite: print("skip",target);continue
            try: generate(q,target,infer,**kw)
            except Exception as e: print(f"失敗 {q}: {e}",file=sys.stderr);errors+=1
        return int(errors>0)
    generate(a.input,a.output,infer,**kw)
    return 0

if __name__=="__main__":raise SystemExit(main())
