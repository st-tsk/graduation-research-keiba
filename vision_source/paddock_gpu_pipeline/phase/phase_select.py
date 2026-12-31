"""Reference-free stride event candidates from time series of SuperAnimal poses.
One event type for every horse, no reference image or target morphology.
A three-sample median smooths relative positions (one-sample buffering).
Candidates are provisional; occlusion/landmark errors must be reviewed.
"""
from pathlib import Path
import argparse, json, csv, hashlib, warnings
import numpy as np
PAWS=('front_left_paw','front_right_paw','back_left_paw','back_right_paw')

def median3(x):
    x=np.asarray(x,float)
    y=np.full_like(x,np.nan)
    for i in range(1,len(x)-1):
        a=x[i-1:i+2]
        if np.isfinite(a).all(): y[i]=np.median(a)
    return y

def select(cache, stride=3, fps=30000/1001, side='left', direction=1, limb='front', frame_size=(1280,720)):
    d=np.load(cache)
    names=list(d['names']); raw=d['raw'][::stride]; boxes=d['boxes'][::stride]
    ix=lambda s:names.index(s)
    p=raw[:,ix(limb+'_'+side+'_paw')]
    s=raw[:,ix(limb+'_'+side+'_thai')]
    a=raw[:,ix('back_base')]; b=raw[:,ix('back_end')]
    legs=raw[:,[ix(k) for k in PAWS]]
    # Relative x uses torso length as scale, so zoom/pan are largely canceled.
    axis=b[:,:2]-a[:,:2]; L=np.linalg.norm(axis,axis=1)
    with np.errstate(invalid='ignore',divide='ignore'):
        u=direction*(p[:,0]-s[:,0])/L
        y=p[:,1]/L; yrel=(p[:,1]-s[:,1])/L
        pts=np.where(legs[:,:,2]>=.22,legs[:,:,1],np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ground=np.nanmax(pts,axis=1)
        gap=np.maximum(0,ground-p[:,1])/L
        tilt=np.abs(np.degrees(np.arctan2(axis[:,1],direction*axis[:,0])))
    conf=np.minimum.reduce([p[:,2],s[:,2],a[:,2],b[:,2]])
    good=(conf>=.23)&(L>.26*boxes[:,2])&(tilt<23)&(axis[:,0]*direction>0)&(np.isfinite(boxes).all(1))
    good&=(boxes[:,0]>5)&(boxes[:,1]>5)&(boxes[:,0]+boxes[:,2]<frame_size[0]-5)&(boxes[:,1]+boxes[:,3]<frame_size[1]-5)
    good&=(yrel>.30)&(gap<.20)
    u[~good]=np.nan
    sm=median3(u)
    entries=[];touch=[]
    for i in range(3,len(u)-3):
        # Relative toe goes from forward to backward under support.
        # Require progression on both sides, avoiding single-frame coincidences.
        if not np.isfinite(sm[i-1:i+2]).all():continue
        # candidate crossing: choose observed sample closest to zero
        if sm[i]<=0<sm[i+1] or sm[i-1]<0<=sm[i]:
            k=min([i,i+1] if sm[i]<=0 else [i-1,i],key=lambda j:abs(sm[j]))
            if any(r['sample']==k for r in entries):continue
            lo=max(0,k-3); hi=min(len(u),k+4)
            left=sm[lo:k];right=sm[k+1:hi]
            if not np.isfinite(left).any() or not np.isfinite(right).any():continue
            advance=np.nanmax(right)-np.nanmin(left)
            if advance<.06 or np.nanmin(left)>-.015 or np.nanmax(right)<.015 or abs(u[k])>.12 or gap[k]>.12:continue
            score=abs(u[k])+gap[k]*1.4+.12*(1-conf[k])+.02*tilt[k]/23
            entries.append(dict(sample=int(k),frame=int(k*stride),time_sec=float(k*stride/fps),u=float(u[k]),sm=float(sm[k]),gap=float(gap[k]),conf=float(conf[k]),advance=float(advance),score=float(score)))
        # touchdown proxy: forwardmost relative toe at swing->stance transition.
        if sm[i]<=sm[i-1] and sm[i]<sm[i+1] and sm[i]<-.035:
            left=sm[i-3:i];right=sm[i+1:i+4]
            if not np.isfinite(left).any() or not np.isfinite(right).any():continue
            travel=min(np.nanmax(left)-sm[i],np.nanmax(right)-sm[i])
            if travel<.035 or gap[i]>.09:continue
            score=gap[i]*1.5+.12*(1-conf[i])+.02*tilt[i]/23+.04*max(0,.10-travel)
            touch.append(dict(sample=int(i),frame=int(i*stride),time_sec=float(i*stride/fps),u=float(u[i]),sm=float(sm[i]),gap=float(gap[i]),conf=float(conf[i]),advance=float(travel),score=float(score)))
    # Select the best temporal event candidate; retain others for quality review.
    return {'midstance':sorted(entries,key=lambda r:r['score']),'contact_proxy':sorted(touch,key=lambda r:r['score'])},(raw,boxes,good,u,sm,gap,conf)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cache',type=Path);ap.add_argument('--stride',type=int,default=3);ap.add_argument('--side',default='left',choices=['left','right']);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    r,_=select(args.cache,args.stride,side=args.side)
    args.out.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
