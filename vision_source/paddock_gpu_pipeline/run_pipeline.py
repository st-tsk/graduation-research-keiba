"""CPU extraction using the previously approved methods; offline phase selection."""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys, time, shutil, os
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'g'))
from generate import NAMES, EDGES, draw,probe
from g_dynamic import GPlus,OriginalGSmoother
from local_luminance import export as lumi_export

def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

def encoder(path,w,h,fps):
    return subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),'-i','-','-an','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black','-c:v','libx264','-threads','1','-preset','fast','-crf','21','-profile:v','baseline','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)

def run(command,log):
    with log.open('w',encoding='utf-8') as fp:
        p=subprocess.run(command,stdout=fp,stderr=subprocess.STDOUT)
    if p.returncode: raise RuntimeError(f'Step failed, see {log}')
def normalized_second_diff(x,boxes):
    a=np.linalg.norm(np.diff(x[:,:,:2],n=2,axis=0),axis=2)/boxes[2:,2,None]*100
    a=a[:,['antler' not in k for k in NAMES]]
    a=a[np.isfinite(a)]
    return {str(k):float(np.percentile(a,k)) if len(a) else None for k in (50,95,99)}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--threads',default=4,type=int);p.add_argument('--direction',choices=['auto','left','right'],default='auto')
    p.add_argument('--adopt-existing-g',action='store_true',help='Only for G output that was just produced from exactly the supplied input and verified by operator')
    a=p.parse_args();src=a.input.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(a.threads)
    device=os.environ.get('PADDOCK_DEVICE','cuda')
    if device not in ('cpu','cuda'):raise ValueError('PADDOCK_DEVICE must be cpu or cuda')
    os.environ['PADDOCK_DEVICE']=device
    if device=='cuda':
        import torch
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no automatic CPU fallback')
    print('Inference device:',device,flush=True)
    w,h,fps,n=probe(src)
    with src.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
    marker=out/'source.json'
    source_info={'source_filename':src.name,'sha256':sha,'frames':n,'fps':float(fps),'width':w,'height':h,'inference_device':device}
    if marker.exists() and json.loads(marker.read_text())!=source_info:raise ValueError('Different source. Choose a new output directory.')
    if not (out/'G.npz').exists():
        if a.adopt_existing_g:raise ValueError('G output missing')
        run([sys.executable,str(ROOT/'g/run_g.py'),'--input',str(src),'--output',str(out/'G.mp4'),'--threads',str(a.threads)],out/'G.log')
    elif not marker.exists() and not a.adopt_existing_g:
        raise ValueError('Existing G output without known provenance; use a new directory')
    write_json(marker,source_info)
    with np.load(out/'G.npz',allow_pickle=False) as d: z={k:d[k] for k in d.files}
    assert tuple(z['names'])==NAMES and len(z['G'])==n and probe(out/'G.mp4')[3]==n
    F,G,boxes=z['F'],z['G'],z['boxes']
    test=OriginalGSmoother(NAMES,float(fps))
    if not np.array_equal(np.array([test(f) for f in F]),G,equal_nan=True):raise RuntimeError('G reproducibility check failed')
    plus=GPlus(NAMES,float(fps),strength=1.25)
    gp,fc,flags,resid,limits=map(np.array,zip(*(plus(f,b) for f,b in zip(F,boxes))))
    assert np.array_equal(np.isfinite(gp),np.isfinite(G))
    np.savez_compressed(out/'Gplus_coordinates.npz',**z,Gplus=gp,F_corrected=fc,guarded=flags,innovation_px=resid,innovation_limit_px=limits,time_sec=np.arange(n)/float(fps),source_sha256=sha)
    np.savez_compressed(out/'phase_cache.npz',names=z['names'],raw=z['raw'],boxes=boxes,source_sha256=sha)
    visible=np.isfinite(gp).all(-1)&np.array(['antler' not in k for k in NAMES])
    ed=[(NAMES.index(k),NAMES.index(v)) for k,v in EDGES]
    mask_video=encoder(out/'Gplus_markers.mp4',w,h,fps)
    compare=encoder(out/'original_Gplus_comparison.mp4',w*2,h,fps)
    cap=cv2.VideoCapture(str(src)); snapshot=False
    try:
        for i in range(n):
            ok,img=cap.read()
            if not ok:raise RuntimeError('Original frame missing')
            sk=draw(gp[i],ed,w,h,radius=7,thickness=3,confidence=.30)[0]
            mask_video.stdin.write(sk.tobytes())
            twin=np.concatenate((img,sk),axis=1)
            for x,title in [(0,'Original'),(w,f'G+ | {i+1}/{n} | visible {visible[i].sum()}/35')]:
                cv2.rectangle(twin,(x,0),(x+w,37),(20,20,20),-1)
                cv2.putText(twin,title,(x+12,27),cv2.FONT_HERSHEY_SIMPLEX,.8,(240,240,240),2,cv2.LINE_AA)
            compare.stdin.write(twin.tobytes())
            if not snapshot and i>=n//2:cv2.imwrite(str(out/'skeleton_comparison.png'),twin);snapshot=True
        for proc in (mask_video,compare):
            proc.stdin.close()
            if proc.wait():raise RuntimeError('ffmpeg failed')
    finally:
        cap.release()
        for proc in (mask_video,compare):
            if not proc.stdin.closed:proc.stdin.close()
            if proc.poll() is None:proc.terminate();proc.wait()
    assert probe(out/'Gplus_markers.mp4')[3]==n and probe(out/'original_Gplus_comparison.mp4')[3]==n
    m={'frames':n,'fps':float(fps),'mean_visible':float(visible.sum()/n),'missing_rate':float(1-visible.sum()/(n*35)),'guarded_fraction':float((flags&visible).sum()/visible.sum()) if visible.sum() else None,'G_second_diff_pct_bbox_width':normalized_second_diff(G,boxes),'Gplus_second_diff_pct_bbox_width':normalized_second_diff(gp,boxes),'G_elapsed_sec':json.loads((out/'G.json').read_text())['elapsed_sec']}
    write_json(out/'metrics.json',m)
    raw=z['raw']
    ax=raw[:,NAMES.index('back_end'),0]-raw[:,NAMES.index('back_base'),0]
    good=np.isfinite(ax)&(raw[:,NAMES.index('back_end'),2]>=.23)&(raw[:,NAMES.index('back_base'),2]>=.23)
    direction=a.direction
    if direction=='auto':
        if good.sum()<5:raise RuntimeError('Insufficient direction evidence')
        direction='left' if np.median(ax[good])>0 else 'right'
    print('G+ complete:',m,'direction=',direction,flush=True)
    phase=out/'phase'
    # On rerun skip completed phase only if selection exists; incomplete results
    # are not silently overwritten.
    if not (phase/'selection.json').exists():
        run([sys.executable,str(ROOT/'phase/run_phase.py'),'--video',str(src),'--cache',str(out/'phase_cache.npz'),'--out',str(phase),'--stride','3','--direction',direction],out/'phase.log')
    selection=json.loads((phase/'selection.json').read_text())
    if not selection['accepted']:
        write_json(out/'status.json',{'skeleton':'done','contour':'no_valid_event','luminance':'not_computed','direction':direction})
        print('No valid phase; not inventing silhouette',flush=True)
        return
    k=int(selection['best']['frame'])
    length=float(np.linalg.norm(raw[k,NAMES.index('back_end'),:2]-raw[k,NAMES.index('back_base'),:2]))
    if not np.isfinite(length) or length<=0:raise ValueError('No valid body length')
    sel=phase/'selected'
    lm=lumi_export(sel/'original.png',sel/'mask.png',length,out/'luminance')
    # Coordinate annotation at original selected source frame. Only measured IDs.
    im=cv2.imread(str(sel/'original.png'))
    for j,name in enumerate(NAMES):
        x,y,c=raw[k,j]
        if 'antler' in name or not np.isfinite([x,y,c]).all() or c<.23:continue
        cv2.circle(im,(int(x),int(y)),4,(0,255,255),-1);cv2.putText(im,str(j),(int(x)+6,int(y)-4),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
    cv2.imwrite(str(out/'selected_frame_marker_ids.png'),im)
    write_json(out/'marker_schema.json',{'coordinate_frame':'original video pixels (raw), Gplus torso-translation-stabilized pixels (distinct coordinate frame)','marker_ids':{str(i):k for i,k in enumerate(NAMES)},'excluded':'antler IDs','selected_frame':k,'fps':float(fps),'source_sha256':sha,'body_length_px':length})
    write_json(out/'status.json',{'skeleton':'done','contour':'candidate_requires_review','luminance':'done_same_frame','direction':direction,'selected_frame':k,'time_sec':k/float(fps),'body_length_px':length,'luminance_metadata':lm})
    print('All 3 modalities computed; human review necessary',flush=True)

if __name__=='__main__':main()
