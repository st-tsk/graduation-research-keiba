"""CPU video-to-G; or reproduce the reference G from saved E coordinates."""
import argparse, os
from fractions import Fraction
from pathlib import Path
import hashlib, json, subprocess, time
import cv2, numpy as np
from generate import NAMES, EDGES, Inference, draw, probe
from compare import Fusion
from g_stream import GStream
from normalize_smooth import stats

BASE=Path(__file__).resolve().parent
REF=BASE/'reference'/'keiaesena_reference.npz'
META=None
ED=[(NAMES.index(a),NAMES.index(b)) for a,b in EDGES]


def main():
    parser=argparse.ArgumentParser(description='G方式：SuperAnimal + LK + 胴体基準 + 適応型平滑化')
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--input',type=Path,help='元の動画（MP4等）')
    group.add_argument('--demo',action='store_true',help='同梱済みE座標から元映像やモデルなしでGを再現')
    parser.add_argument('--output',type=Path,required=True,help='G方式の出力MP4')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--pose-cache',action='store_true',help='実験に使用した完全に同じ元動画の場合だけ保存済み推定座標を利用')
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args()
    if args.threads<1 or args.output.suffix.lower()!='.mp4':
        parser.error('threadsは1以上、outputは.mp4')
    if args.demo and args.pose_cache: parser.error('demoとpose-cacheは併用不可')
    out=args.output.resolve()
    if args.input and args.input.resolve()==out: parser.error('別の出力パスを指定')
    for f in [out,out.with_suffix('.npz'),out.with_suffix('.json')]:
        if f.exists() and not args.overwrite: parser.error(f'既に存在します: {f}（--overwriteで上書き）')
    cv2.setNumThreads(args.threads)
    if args.demo or args.pose_cache:
        META=json.loads((REF.parent/'source.json').read_text())
        with np.load(REF) as data:
            ref={k:data[k] for k in data.files}
        if tuple(ref['names'])!=NAMES: raise RuntimeError('reference ID mismatch')
    else: ref=None
    if args.demo:
        w,h,fps,n=META['width'],META['height'],Fraction(META['fps']),META['frames']
        cap=None; infer=None
    else:
        w,h,fps,n=probe(args.input)
        if args.pose_cache:
            with args.input.open('rb') as src: digest=hashlib.file_digest(src,'sha256').hexdigest()
            if digest!=META['sha256'] or (w,h,str(fps),n)!=(META['width'],META['height'],META['fps'],META['frames']):
                parser.error('pose-cacheはreference/source.jsonのSHA256と一致する元動画のみに使用できます')
            infer=None
        else:
            infer=Inference('rtmpose_s',args.threads,.20)
        cap=cv2.VideoCapture(str(args.input))
        if not cap.isOpened():raise RuntimeError('動画を開けません')
    tracker=Fusion(strict=True,relaxed=True)
    stream=GStream(NAMES,fps=float(fps),target=(650.*w/1280,275.*h/720))
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=out.with_name(out.stem+'.partial.mp4')
    # Same G rendering parameters as prior experiment. Pad odd dimensions for H.264.
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),'-i','-',
         '-f','lavfi','-i','anullsrc=r=44100:cl=stereo','-map','0:v','-map','1:a',
         '-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black',
         '-c:v','libx264','-threads','1','-preset','fast','-crf','21','-profile:v','baseline',
         '-pix_fmt','yuv420p','-c:a','aac','-b:a','64k','-shortest','-movflags','+faststart',str(temp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    E=[];F=[];G=[];boxes=[];raws=[];anchors=[];modes=[]
    start=time.perf_counter()
    try:
        for i in range(n):
            if args.demo:
                p=ref['E'][i]
                b=ref['boxes'][i]
                raw=ref['raw'][i]
            else:
                ok,im=cap.read()
                if not ok: raise RuntimeError(f'動画の読み込みが中断されました ({i}/{n})')
                if args.pose_cache:raw,b=ref['raw'][i],ref['boxes'][i]
                else:
                    raw=infer(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
                    b=infer.last_bbox
                b=np.asarray(b if b is not None else [np.nan]*4)
                b_arg=b if np.isfinite(b).all() else None
                p=tracker(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),raw,b_arg)
            gp,fp,anc,mode=stream(p,b)
            raws.append(raw.copy());E.append(p.copy());F.append(fp);G.append(gp);boxes.append(b.copy());anchors.append(anc);modes.append(mode)
            pic=draw(gp,ED,w,h,radius=7,thickness=3,confidence=.30)[0]
            proc.stdin.write(np.ascontiguousarray(pic).tobytes())
            if i==0 or (i+1)%60==0: print(f'{i+1}/{n} frames',flush=True)
        proc.stdin.close()
        if proc.wait()!=0: raise RuntimeError('FFmpeg encoding failed')
        if probe(temp)[3]!=n: raise RuntimeError('出力フレーム数が不一致')
        temp.replace(out)
    finally:
        if cap is not None: cap.release()
        if not proc.stdin.closed: proc.stdin.close()
        if proc.poll() is None: proc.terminate(); proc.wait()
        if temp.exists(): temp.unlink()
    E,F,G,boxes=map(np.asarray,(E,F,G,boxes))
    src=ref['E_sources'] if args.demo else np.array(tracker.sources)
    np.savez_compressed(out.with_suffix('.npz'),names=np.array(NAMES),raw=np.asarray(raws),E=E,F=F,G=G,boxes=boxes,
                        anchors=np.array(anchors),modes=np.array(modes),E_sources=src,fps=float(fps))
    result={'frames':len(G),'fps':float(fps),'mode':'demo' if args.demo else 'cached_pose' if args.pose_cache else os.environ.get('PADDOCK_DEVICE','cuda')+'_inference',
            'elapsed_sec':time.perf_counter()-start,'methods':{k:stats(x,boxes,NAMES) for k,x in [('E',E),('F',F),('G',G)]}}
    out.with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
