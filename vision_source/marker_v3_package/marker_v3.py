"""Fixed35-left-v3: separate, versioned skeleton outputs. No VLM calls."""
from pathlib import Path
import argparse, hashlib, json, os, sys, tempfile, subprocess, shutil
from fractions import Fraction
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from marker_schema import NAMES, EDGES, color
from fixed35_core import IDS, run
ROOT=Path(__file__).resolve().parent
VERSION='fixed35_left_v3'
LEFT={24:27,25:28,26:29,31:32,33:34,30:35}
RIGHT={v:k for k,v in LEFT.items()}
LEGS={'front_left':[24,25,26],'front_right':[27,28,29],'back_left':[31,33,30],'back_right':[32,34,35]}
ED=[(NAMES.index(a),NAMES.index(b)) for a,b in EDGES if NAMES.index(a) in IDS and NAMES.index(b) in IDS]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save_json(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def quality(mask,points,fps,temporal=False):
    paired=mask[:,points].all(axis=1)
    if temporal:
        n=int(np.ceil(6*fps))
        if len(paired)<n:return {'pass':False,'observed_fraction':float(paired.mean()),'window':None}
        count=np.convolve(paired.astype(int),np.ones(n,dtype=int),'valid');k=int(np.argmax(count))
        f=float(count[k]/n)
        return {'pass':bool(f>=.60),'observed_fraction':f,'window':[k,k+n]}
    f=float(paired.mean())
    return {'pass':bool(paired.sum()>=np.ceil(2*fps)),'observed_fraction':f,'window':[0,len(paired)]}
def select_points(mask,points,fps,temporal=False):
    """New side-neutral feature only. Preserve predefined/anatomical/bilateral definitions separately.
    No per-frame side switching. This is a quality-screening helper, not a measurement engine."""
    points=list(map(int,points))
    if not points or any(p not in IDS for p in points):raise ValueError('invalid marker IDs')
    if any(p in LEFT for p in points) and any(p in RIGHT for p in points):
        return {'status':'bilateral_no_substitution','points':points,'quality':quality(mask,points,fps,temporal)}
    l=[RIGHT.get(p,p) for p in points]
    r=[LEFT.get(p,p) for p in l]
    lq=quality(mask,l,fps,temporal);rq=quality(mask,r,fps,temporal)
    if lq['pass']:side='left' if l!=r else 'not_limb';take=l;q=lq
    elif l!=r and rq['pass']:side='right_fallback';take=r;q=rq
    else:return {'status':'unavailable','points':None,'left_quality':lq,'right_quality':rq}
    return {'status':side,'points':take,'quality':q,'left_quality':lq,'right_quality':rq}
def rate(x):
    return str(Fraction(float(x)).limit_denominator(100000))
def render(path,q,pred,w,h,fps,source=None):
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',rate(fps),'-i','-','-an','-c:v','libx264','-preset','fast','-threads','2','-crf','21','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    enc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    dec=None
    try:
        if source:dec=subprocess.Popen(['ffmpeg','-v','error','-i',str(source),'-an','-f','rawvideo','-pix_fmt','rgb24','-threads','1','-'],stdout=subprocess.PIPE)
        try: font=ImageFont.truetype('DejaVuSans.ttf',max(14,round(w/64)))
        except OSError:font=ImageFont.load_default()
        for t,points in enumerate(q):
            if dec:
                raw=dec.stdout.read(w*h*3)
                if len(raw)!=w*h*3:raise ValueError('source frame count mismatch')
                im=Image.frombytes('RGB',(w,h),raw)
            else:im=Image.new('RGB',(w,h))
            draw=ImageDraw.Draw(im)
            for a,b in ED:
                pts=[tuple(points[a]),tuple(points[b])]
                inferred=bool(pred[t,a] or pred[t,b]);right=a in RIGHT or b in RIGHT
                c=(221,150,60) if inferred else (154,154,154) if right else (120,245,220)
                if dec:draw.line(pts,fill=(20,20,20),width=6)
                draw.line(pts,fill=c,width=3)
            for i in IDS:
                x,y=points[i];r=6;c=color(NAMES[i])[::-1]
                if i in RIGHT:c=(235,92,92)
                if i in LEFT:c=(55,240,125)
                draw.ellipse((x-r-2,y-r-2,x+r+2,y+r+2),fill=(12,12,12))
                if pred[t,i]:draw.ellipse((x-r,y-r,x+r,y+r),outline=(255,181,37),width=3)
                else:draw.ellipse((x-r,y-r,x+r,y+r),fill=c)
            if dec:
                draw.rectangle((0,0,w,38),fill=(15,20,26))
                draw.text((10,6),f'35/35 | green: left | red: right | orange ring: predicted ({pred[t].sum()})',font=font,fill='white')
            enc.stdin.write(im.tobytes())
        if dec and dec.stdout.read(1):raise ValueError('source contains extra frames')
        enc.stdin.close()
        if enc.wait()!=0 or (dec and dec.wait()!=0):raise RuntimeError('ffmpeg failed')
    finally:
        if not enc.stdin.closed:enc.stdin.close()
        if enc.poll() is None:enc.kill();enc.wait()
        if dec and dec.poll() is None:dec.kill();dec.wait()
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','json',str(path)]))
    if int(probe['streams'][0]['nb_read_frames'])!=len(q):raise RuntimeError('rendered frame count mismatch')
def process(old,out,source=None):
    old=old.resolve();out=out.resolve()
    if old==out or out.is_relative_to(old):raise ValueError('output must be separate from old results')
    zpath=old/'Gplus_coordinates.npz';oldhash=sha(zpath)
    if out.exists():
        if not (out/'status.json').is_file():raise ValueError('existing incomplete destination, not overwritten')
        s=json.loads((out/'status.json').read_text())
        if s.get('version')==VERSION and s.get('old_coordinates_sha256')==oldhash and all((out/x).is_file() for x in ('Fixed35_coordinates.npz','Fixed35_markers.mp4','limb_quality.json')) and (source is None or ((out/'Fixed35_overlay.mp4').is_file() and sha(source)==s.get('source_sha256'))):
            return {'status':'skipped','out':str(out)}
        raise ValueError('destination exists with different provenance or missing files; choose a new path')
    z=np.load(zpath,allow_pickle=False)
    if tuple(z['names'])!=NAMES:raise ValueError('marker schema mismatch')
    x=z['Gplus'][...,:2].astype(float);fps=float(z['fps']);boxes=z['boxes']
    if not len(x) or not np.isfinite(fps) or fps<=0:raise ValueError('invalid source')
    initial=min(len(x),max(1,round(fps*1.5)));lag=max(1,round(fps*.2))
    if not np.isfinite(boxes[:initial,2]).any():raise ValueError('missing bbox evidence')
    ref=np.load(ROOT/'reference_pose.npz')
    template_ids=IDS[~np.isfinite(x[:initial,IDS]).all(-1).any(0)]
    q,observed,corrected=run(x,boxes,fps,initial,lag,reference=(ref['xy'],float(ref['width'])))
    assert np.isfinite(q[:,IDS]).all() and np.isfinite(q).all(-1).sum(1).min()==35
    predicted=np.isfinite(q).all(-1)&~observed
    # Confidence screen: only G+ observations, not interpolated points; flag large added corrections.
    width=np.where(np.isfinite(boxes[:,2])&(boxes[:,2]>0),boxes[:,2],np.nanmedian(boxes[:,2]))
    correction=np.linalg.norm(q-x,axis=-1)
    usable=observed & (correction<=.04*width[:,None])
    # Explicit visible-side preference only for newly defined unilateral features.
    limb={name:{'marker_ids':p,'observed_fraction':float(observed[:,p].all(1).mean()),'direct':quality(usable,p,fps),'temporal':quality(usable,p,fps,True)} for name,p in LEGS.items()}
    selection={k:{'direct':select_points(usable,p,fps),'temporal':select_points(usable,p,fps,True)} for k,p in [('front',LEGS['front_left']),('back',LEGS['back_left'])]}
    meta=json.loads((old/'source.json').read_text());w,h=int(meta['width']),int(meta['height'])
    sh=str(z['source_sha256'])
    if meta['sha256']!=sh or int(meta['frames'])!=len(x):raise ValueError('source metadata mismatch')
    if source:
        if sha(source)!=sh:raise ValueError('overlay source hash does not match')
        shift=z['anchors']-np.array([650*w/1280,275*h/720])
        if np.nanmax(abs(z['E'][...,:2]-z['F'][...,:2]-shift[:,None,:]))>.005:raise ValueError('inverse translation check failed')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.fixed35-',dir=out.parent) as td:
        tmp=Path(td)/'complete';tmp.mkdir()
        np.savez_compressed(tmp/'Fixed35_coordinates.npz',names=z['names'],marker_ids=IDS,xy=q,original_Gplus=z['Gplus'],observed=observed,predicted=predicted,corrected=corrected,usable_observed=usable,fps=fps,boxes=boxes,time_sec=np.arange(len(x))/fps,source_sha256=sh,template_initialized_ids=template_ids)
        save_json(tmp/'limb_quality.json', {'version':VERSION,'limbs':limb,'preferred_limb':selection,'thresholds':{'min_direct_seconds':2,'min_temporal_joint_observed_fraction':.60,'temporal_window_seconds':6,'max_additional_correction_bbox_fraction':.04}, 'warning':'Quality screening does not prove anatomical accuracy. Left preference only for new unilateral feature selection; no fixed-definition or bilateral substitution.'})
        render(tmp/'Fixed35_markers.mp4',q,predicted,w,h,fps)
        if source:render(tmp/'Fixed35_overlay.mp4',q+shift[:,None,:],predicted,w,h,fps,source)
        status={'status':'done','version':VERSION,'frames':len(x),'marker_count':35,'predicted_fraction':float(predicted[:,IDS].mean()),'template_initialized_ids':template_ids.tolist(),'initial_frames':initial,'lag_frames':lag,'old_coordinates_sha256':oldhash,'source_sha256':sh,'previous_result':str(old),'manual_accuracy_validated':False}
        save_json(tmp/'status.json',status);tmp.rename(out)
    return {**status,'selected':{k:{s:v['status'] for s,v in a.items()} for k,a in selection.items()}}
def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--results',type=Path,help='existing result folder or root')
    g.add_argument('--new-video',type=Path,help='raw MP4; calls existing GPU pipeline')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--pipeline',type=Path)
    p.add_argument('--source-video',type=Path,help='exact original for a single existing result overlay')
    p.add_argument('--threads',type=int,default=4);p.add_argument('--limit',type=int);p.add_argument('--continue-on-error',action='store_true')
    a=p.parse_args()
    if a.new_video:
        if not a.pipeline: p.error('--new-video requires --pipeline pointing to run_pipeline.py')
        if a.out.exists():p.error('choose a new output directory')
        raw=a.out.parent/(a.out.name+'_extraction')
        if raw.exists():p.error('choose a new output directory; existing extraction can be reused with --results')
        subprocess.run([sys.executable,str(a.pipeline),'--input',str(a.new_video),'--out',str(raw),'--threads',str(a.threads)],check=True)
        print(json.dumps(process(raw,a.out,a.new_video),ensure_ascii=False));return
    root=a.results.resolve();out=a.out.resolve()
    if not root.is_dir():p.error('results folder not found')
    if out==root or out.is_relative_to(root):p.error('out must be outside old results root')
    if (root/'Gplus_coordinates.npz').is_file():
        print(json.dumps(process(root,out,a.source_video),ensure_ascii=False));return
    if a.source_video:p.error('--source-video is for a single existing result')
    paths=sorted(root.rglob('Gplus_coordinates.npz'))
    if not paths:p.error('no Gplus_coordinates.npz found')
    attempted=done=errors=0
    for z in paths:
        dest=out/z.parent.relative_to(root)
        if a.limit is not None and attempted>=a.limit:break
        try:
            result=process(z.parent,dest)
            if result['status']!='skipped':attempted+=1
            done+=1;print(json.dumps({'key':str(z.parent.relative_to(root)),**result},ensure_ascii=False),flush=True)
        except Exception as e:
            attempted+=1;errors+=1;print(json.dumps({'key':str(z.parent.relative_to(root)),'status':'failed','error':str(e)},ensure_ascii=False),flush=True)
            if not a.continue_on_error:break
    print(json.dumps({'found':len(paths),'completed_or_skipped':done,'attempted':attempted,'errors':errors}))
    if errors:sys.exit(1)
if __name__=='__main__':main()
