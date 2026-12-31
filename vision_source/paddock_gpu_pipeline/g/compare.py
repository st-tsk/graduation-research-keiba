"""Causal, CPU-only benchmark of fixed SuperAnimal landmark IDs.
Each method sees the current frame and its own earlier states only.
No future-frame interpolation, and missing points are never invented.
"""
from __future__ import annotations
import argparse, json, time, os, sys, subprocess
from pathlib import Path
import numpy as np
import cv2

# For standalone package, generate.py and track.py live next to this file.
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent/'paddock_tracking_cpu'))
from generate import Inference, NAMES, EDGES, draw, probe
from track import PoseTracker, optical_flow

I={n:i for i,n in enumerate(NAMES)}
ED=tuple((I[a],I[b]) for a,b in EDGES)
ANTI=np.array(['antler' in n for n in NAMES])
HEAD=np.array([i for i,n in enumerate(NAMES) if i<15 and not ANTI[i]])
LEGS=[tuple(I[f'{side}_{part}'] for part in ('thai','knee','paw')) for side in ('front_left','front_right','back_left','back_right')]
CORE=[I[n] for n in ('back_base','back_middle','back_end','neck_end')]
def present(a): return np.isfinite(a).all(axis=1)
def xyok(a): return np.isfinite(a[:,:2]).all(axis=1)
def norm(a): return np.linalg.norm(a,axis=-1)
def clean(a):
    a=a.copy();a[ANTI]=np.nan;return a
class CurrentPose:
    """Cached observation of CURRENT frame only; old tracker decides when to invoke it."""
    edges=ED
    def __init__(self):self.last_bbox=None
    def set(self,pose,box):self.pose=pose;self.last_bbox=box
    def __call__(self,rgb):return self.pose.copy()
class HorseMask:
    def __init__(self):
        import torch
        from torchvision.models.segmentation import lraspp_mobilenet_v3_large, LRASPP_MobileNet_V3_Large_Weights
        self.torch=torch;w=LRASPP_MobileNet_V3_Large_Weights.DEFAULT
        self.model=lraspp_mobilenet_v3_large(weights=w).cpu().eval()
        self.horse=w.meta['categories'].index('horse')
        self.person=w.meta['categories'].index('person')
        self.mean=torch.tensor([.485,.456,.406])[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225])[None,:,None,None]
    def __call__(self,rgb,box):
        if box is None:return None
        H,W=rgb.shape[:2];x,y,w,h=box
        x1=max(0,int(x-.13*w));x2=min(W,int(x+1.13*w))
        y1=max(0,int(y-.12*h));y2=min(H,int(y+1.12*h))
        if x2-x1<40 or y2-y1<40:return None
        crop=rgb[y1:y2,x1:x2];size=(384,max(160,round(384*crop.shape[0]/crop.shape[1]/16)*16))
        if size[1]>512:size=(max(160,round(512*crop.shape[1]/crop.shape[0]/16)*16),512)
        a=cv2.resize(crop,size)
        with self.torch.inference_mode():
            a=self.torch.from_numpy(a.copy()).permute(2,0,1)[None].float()/255
            a=self.model((a-self.mean)/self.std)['out'][0].argmax(0).numpy().astype(np.uint8)
        lab=cv2.resize(a,(x2-x1,y2-y1),interpolation=cv2.INTER_NEAREST)
        horse=(lab==self.horse).astype(np.uint8)
        if horse.sum()<.12*w*h:return None # do not trust failed segmentation
        full=np.zeros((H,W),np.uint8);full[y1:y2,x1:x2]=horse
        # Exact in-mask or close to boundary, tolerating projected joints and thin hooves.
        return cv2.distanceTransform(1-full,cv2.DIST_L2,3)

def pose_gate(p,box,dist=None,threshold=.38):
    """Current image geometry check. No fixed stride or gait template."""
    p=clean(p);ok=present(p)&(p[:,2]>=threshold)
    if box is None:return np.full_like(p,np.nan)
    x,y,w,h=box;xy=p[:,:2]
    ok&=(xy[:,0]>=x-.08*w)&(xy[:,0]<=x+1.08*w)&(xy[:,1]>=y-.08*h)&(xy[:,1]<=y+1.10*h)
    if dist is not None:
        for j in np.flatnonzero(ok):
            px,py=np.round(xy[j]).astype(int)
            tol=max(7, h*(.075 if any(j in leg for leg in LEGS) else .05))
            if not (0<=py<dist.shape[0] and 0<=px<dist.shape[1]) or dist[py,px]>tol:ok[j]=False
    p[~ok]=np.nan
    # Detect errant face/ear markers using robust center of visible head group.
    ih=HEAD[present(p)[HEAD]]
    if len(ih)>=4:
        center=np.nanmedian(p[ih,:2],axis=0)
        bad=ih[norm(p[ih,:2]-center)>max(45,.26*w)]
        p[bad]=np.nan
    # Orientation from current withers/rump where credible.
    a,b=I['back_base'],I['back_end']
    if present(p)[a] and present(p)[b]:
        axial=p[b,:2]-p[a,:2];L=norm(axial)
        if .20*w<L<.88*w and abs(axial[1])<.38*h:
            u=axial/L
            for k,leg in enumerate(LEGS):
                for j in leg:
                    if not present(p)[j]:continue
                    q=np.dot(p[j,:2]-p[a,:2],u)/L
                    lo,hi=(-.60,.83) if k<2 else (.14,1.63)
                    if q<lo or q>hi:p[j]=np.nan
    return p

def geometry_trim(p,box,quality):
    """Reject isolated outliers rather than pulling them into an imagined horse."""
    if box is None:return p
    _,_,w,h=box; p=p.copy()
    # Keep an anatomical link only if it fits within broad body-size scaled bounds.
    limits=[]
    for a,b in ED:
        na,nb=NAMES[a],NAMES[b]
        if ANTI[a] or ANTI[b]:continue
        if a in HEAD and b in HEAD:
            cap=.23*w
            if ('earbase' in na and 'earend' in nb):cap=.20*w
        elif any(a in leg and b in leg for leg in LEGS): cap=.59*h
        elif ('back_base'==na and 'back_middle'==nb) or ('back_middle'==na and 'back_end'==nb):cap=.56*w
        elif a in HEAD or b in HEAD:cap=.40*w
        elif ('tail_base'==na and 'tail_end'==nb):cap=.74*h
        else:cap=.81*w
        limits.append((a,b,cap))
    for _ in range(2):
        bad=np.zeros(39);links=np.zeros(39)
        for a,b,cap in limits:
            if not(present(p)[a] and present(p)[b]):continue
            links[a]+=1;links[b]+=1
            d=norm(p[a,:2]-p[b,:2])
            if d>cap:
                sev=min(3.,d/cap)
                bad[a]+=sev;bad[b]+=sev
        # Legs generally ordered down the image, but allow flexion/foreshortening.
        for leg in LEGS:
            for a,b in zip(leg,leg[1:]):
                if present(p)[a] and present(p)[b] and p[b,1]<p[a,1]-.10*h:
                    bad[a]+=1.5;bad[b]+=1.5
        cand=np.flatnonzero(bad>0)
        if not len(cand):break
        # For each offending pair favor well-supported and reliable points;
        # isolated head/limb positions that violate multiple links are removed first.
        priority=bad[cand]/np.maximum(1,links[cand])+.60*(1-quality[cand])
        j=cand[np.argmax(priority)]
        p[j]=np.nan
    return p

class Fusion:
    def __init__(self,strict=False,relaxed=False):
        self.relaxed=relaxed;self.strict=strict;self.prev=np.full((39,3),np.nan,np.float32)
        self.previous_gray=None;self.old_observation=self.prev.copy()
        self.age=np.zeros(39,int);self.edges=ED;self.frame=0;self.sources=[]
    def __call__(self,gray,raw,box,dist=None):
        self.frame+=1
        low=.30 if self.relaxed else .38
        reseed=.34 if self.relaxed else .45
        first=.45 if self.relaxed else .53
        obs=pose_gate(raw,box,dist if self.strict else None,threshold=low) if self.strict else clean(raw)
        if not self.strict:obs[~(present(obs)&(obs[:,2]>=.38))]=np.nan
        P=self.prev;H,W=gray.shape;result=np.full((39,3),np.nan,np.float32)
        quality=np.zeros(39);source=np.zeros(39,np.uint8)
        prior=present(P);valid=present(obs)
        flow=np.full((39,2),np.nan,np.float32);good=np.zeros(39,bool)
        if self.previous_gray is not None and prior.any():
            ix=np.flatnonzero(prior)
            f,g,e=optical_flow(self.previous_gray,gray,P[ix,:2],fb_threshold=1.8,max_step=55,photo_threshold=22.)
            flow[ix]=f;good[ix]=g
        scale=box[2] if box is not None else W*.48;height=box[3] if box is not None else H*.5
        maxagree=max(13,.065*scale);jump=max(25,.115*scale)
        # Every flow point must remain near the current horse, not merely its last bounding box.
        if box is not None:
            x,y,w,h=box; good &= (flow[:,0]>=x-.08*w)&(flow[:,0]<=x+1.08*w)&(flow[:,1]>=y-.08*h)&(flow[:,1]<=y+1.10*h)
        if self.strict and dist is not None:
            for j in np.flatnonzero(good):
                px,py=np.round(flow[j]).astype(int)
                tol=max(7,height*(.075 if any(j in leg for leg in LEGS) else .05))
                if not (0<=py<H and 0<=px<W) or dist[py,px]>tol:good[j]=False
        prevobs=present(self.old_observation)
        stable=valid & prevobs & (norm(obs[:,:2]-self.old_observation[:,:2]) < jump)
        for j in range(39):
            if ANTI[j]:continue
            if valid[j] and good[j]:
                delta=norm(obs[j,:2]-flow[j])
                if delta<=maxagree:
                    # current pose pulls the tracked point back from drift; no fixed position smoothing
                    alpha=.55 if obs[j,2]>=.65 else .3
                    result[j,:2]=(1-alpha)*flow[j]+alpha*obs[j,:2]
                    result[j,2]=obs[j,2];source[j]=3;self.age[j]=0;quality[j]=min(1.,obs[j,2]+.18)
                elif stable[j] and obs[j,2]>=(.48 if self.relaxed else .54):
                    # Contradictory visual evidence: do not jump from one limb to another.
                    if norm(obs[j,:2]-P[j,:2])<jump:
                        result[j]=obs[j];source[j]=2;self.age[j]=0;quality[j]=obs[j,2]
                    # else output missing; a confirmed reappearance may initialize next frame
                elif self.age[j]<3 and delta<1.8*maxagree:
                    result[j,:2]=flow[j];result[j,2]=max(.40,P[j,2]*.96)
                    quality[j]=.45;source[j]=1;self.age[j]+=1
            elif valid[j]:
                # Confirmation by two consecutive current/past pose measurements; never uses future samples.
                if (self.frame==1 and obs[j,2]>=first) or (stable[j] and obs[j,2]>=reseed and (not prior[j] or norm(obs[j,:2]-P[j,:2])<jump)):
                    result[j]=obs[j];source[j]=2;self.age[j]=0;quality[j]=obs[j,2]
            elif good[j] and self.age[j]<4:
                result[j,:2]=flow[j];result[j,2]=max(.40,P[j,2]*.94);quality[j]=.42;source[j]=1;self.age[j]+=1
        if self.strict:
            result=geometry_trim(result,box,quality)
            source[~present(result)]=0
        self.prev=result.copy();self.old_observation=obs.copy();self.previous_gray=gray.copy();self.sources.append(source)
        return result

def stats(arr,boxes,source=None):
    ok=present(arr.reshape(-1,3)).reshape(arr.shape[:2])&~ANTI[None,:]
    both=ok[1:]&ok[:-1]
    speed=norm(arr[1:,:,:2]-arr[:-1,:,:2])
    denom=np.maximum(1,boxes[1:,2,None])
    speed_norm=speed/denom
    j=(both & (speed_norm>.10)).sum()
    out=dict(mean_visible_nonantler=float(ok.sum(axis=1).mean()),missing_rate=float(1-ok.sum()/(len(arr)*35)),
        adjacent_pairs=int(both.sum()),large_jumps=int(j),large_jump_rate=float(j/max(1,both.sum())),
        median_step_px=float(np.median(speed[both])) if both.any() else None)
    if source is not None:
        out['sources']={str(i):int((source==i).sum()) for i in (0,1,2,3)}
    return out

class Writer:
    def __init__(self,path,w,h,fps):
        self.proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    def write(self,f):self.proc.stdin.write(np.ascontiguousarray(f).tobytes())
    def close(self):
        self.proc.stdin.close()
        if self.proc.wait()!=0:raise RuntimeError('ffmpeg failed')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('input');ap.add_argument('--output',required=True);ap.add_argument('--threads',type=int,default=4);ap.add_argument('--model',default='rtmpose_s');ap.add_argument('--limit',type=int);ap.add_argument('--cache',help='optional precomputed current-frame observation file from a previous run, for reproducible algorithm-only tests');a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    w,h,fps,n=probe(a.input);n=min(n,a.limit or n);cv2.setNumThreads(a.threads)
    cached=np.load(a.cache) if a.cache else None
    if cached is None:
        est=Inference(a.model,a.threads,.20); segment=HorseMask()
    else:est=segment=None
    current=CurrentPose();old=PoseTracker(current,interval=10,include_antlers=False)
    fusion=Fusion();strict=Fusion(True)
    methods=['A_framewise','B_previous_LK','C_pose_flow_fusion','D_anatomical_mask_fusion']
    values={k:[] for k in methods};boxes=[];raws=[];mask_count=0;timings=dict(pose=0.,mask=0.,B=0.,C=0.,D=0.)
    cap=cv2.VideoCapture(a.input)
    # Produce outputs at original resolution, plus a synchronized comparison.
    ws={k:Writer(out/f'{k}.mp4',w,h,fps) for k in methods}
    comp=Writer(out/'comparison.mp4',1920,768,fps)
    titles=['Original','A  Frame-by-frame','B  Previous LK','C  Pose + flow','D  Pose + flow + horse mask / anatomy','D  Overlay on original']
    starts=time.perf_counter()
    try:
        for f in range(n):
            ok,im=cap.read()
            if not ok:raise RuntimeError(f'Decoder ended at {f}/{n}')
            rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            t=time.perf_counter()
            if cached is None:
                raw=est(rgb);box=est.last_bbox
            else:
                raw=cached['raw'][f];box=cached['boxes'][f];box=box if np.isfinite(box).all() else None
            timings['pose']+=time.perf_counter()-t
            t=time.perf_counter()
            if segment is not None:dist=segment(rgb,box)
            else:dist=None
            timings['mask']+=time.perf_counter()-t
            mask_count+=dist is not None
            current.set(raw,box)
            pts=[clean(raw)]
            for name,func in [('B',lambda:old(rgb)),('C',lambda:fusion(gray,raw,box)),('D',lambda:strict(gray,raw,box,dist))]:
                t=time.perf_counter();pts.append(func());timings[name]+=time.perf_counter()-t
            raws.append(raw);boxes.append(box if box is not None else [np.nan]*4)
            frames=[]
            for k,p in zip(methods,pts):
                values[k].append(p.copy());pic,_,_=draw(p,ED,w,h,radius=5,thickness=2,confidence=.38)
                ws[k].write(pic);frames.append(pic)
            # Overlay the exact D coordinates on original, not an illustrative skeleton.
            overlay=im.copy(); drawn=frames[-1]; m=np.max(drawn,axis=2)>18;overlay[m]=drawn[m]
            canv=np.zeros((768,1920,3),np.uint8)
            for k,pic in enumerate([im,frames[0],frames[1],frames[2],frames[3],overlay]):
                xx=(k%3)*640;yy=(k//3)*384
                canv[yy:yy+24,xx:xx+640]=(30,30,30)
                cv2.putText(canv,titles[k],(xx+10,yy+17),cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),1,cv2.LINE_AA)
                canv[yy+24:yy+384,xx:xx+640]=cv2.resize(pic,(640,360),interpolation=cv2.INTER_AREA)
                if 1<=k<=4:
                    cnt=int((present(pts[k-1])&~ANTI).sum())
                    cv2.putText(canv,f'{cnt}/35 visible',(xx+480,yy+370),cv2.FONT_HERSHEY_SIMPLEX,.42,(180,180,180),1,cv2.LINE_AA)
            comp.write(canv)
            if (f+1)%30==0 or f==0:print(f'{f+1}/{n}, {time.perf_counter()-starts:.1f}s',flush=True)
    finally:
        cap.release()
        for v in [*ws.values(),comp]:v.close()
    boxes=np.array(boxes); arr={k:np.array(v) for k,v in values.items()}
    data=dict(names=np.array(NAMES),raw=np.array(raws),boxes=boxes,**arr,B_sources=np.array(old.sources),C_sources=np.array(fusion.sources),D_sources=np.array(strict.sources))
    np.savez_compressed(out/'coordinates.npz',**data)
    summary=dict(frames=n,model=a.model,mask_valid_frames=mask_count,old_pose_calls=old.det_calls,timing_sec=timings,methods={k:stats(v,boxes,[None,np.array(old.sources),np.array(fusion.sources),np.array(strict.sources)][i]) for i,(k,v) in enumerate(arr.items())})
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
