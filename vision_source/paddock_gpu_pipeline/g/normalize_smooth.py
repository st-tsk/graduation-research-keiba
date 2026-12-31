"""Causal torso-reference coordinate transform (F) and adaptive smoothing (G)."""
from pathlib import Path
import time,json,numpy as np
BASE=Path(__file__).resolve().parent
ROOTS=('back_base','back_middle','back_end','body_middle_left','body_middle_right','belly_bottom','tail_base')
def present(a):return np.isfinite(a).all(axis=-1)
def normalize(points,boxes,names,target=(650.,275.)):
    # Each landmark votes for a common torso translation using a fixed relative
    # offset recorded when that landmark first became visible. No future frames.
    inds=np.array([list(names).index(k) for k in ROOTS]); target=np.asarray(target)
    offsets=np.full((len(inds),2),np.nan); anchors=[]; mode=[];out=points.copy()
    last_anchor=None;last_box=None
    for i,(p,b) in enumerate(zip(points,boxes)):
        v=present(p[inds]);q=p[inds,:2].astype(float); qscore=p[inds,2]
        bvalid=np.isfinite(b).all()
        bctr=b[:2]+b[2:]/2 if bvalid else None
        width=b[2] if bvalid else 600.
        if last_anchor is None:
            anchor=np.median(q[v],axis=0) if v.any() else (bctr.copy() if bvalid else target.copy())
            mode.append('init')
        else:
            shift=bctr-last_box if bctr is not None and last_box is not None else np.zeros(2)
            shift=np.clip(shift,-.15*width,.15*width)
            predict=last_anchor+shift
            known=v&np.isfinite(offsets).all(-1)
            if known.sum()>=2:
                votes=q[known]-offsets[known]
                median=np.median(votes,axis=0)
                consistent=np.linalg.norm(votes-median,axis=1)<=max(12.,.08*width)
                if consistent.sum()>=2:
                    estimate=np.median(votes[consistent],axis=0)
                    # A single pose glitch must not move the whole rendered horse.
                    delta=estimate-predict; length=np.linalg.norm(delta)
                    limit=max(12.,.05*width)
                    if length>limit:estimate=predict+delta*limit/length
                    anchor=.85*estimate+.15*predict
                    mode.append('torso_votes')
                else:
                    anchor=predict;mode.append('bbox_fallback')
            else:
                anchor=predict;mode.append('bbox_fallback')
        new=v&~np.isfinite(offsets).all(-1)
        if mode[-1] in ('init','torso_votes') or not np.isfinite(offsets).any():
            offsets[new]=q[new]-anchor
        good=present(p)
        out[i,good,:2]=p[good,:2]-anchor+target
        anchors.append(anchor.copy());last_anchor=anchor.copy()
        if bctr is not None:last_box=bctr.copy()
    # Smooth ONLY the reference origin to prevent pose/bbox jitter from
    # moving the whole rendered animal. Causal clipped exponential update.
    measured=np.array(anchors); stabilized=measured.copy()
    for i in range(1,len(stabilized)):
        delta=measured[i]-stabilized[i-1]
        length=np.linalg.norm(delta)
        stabilized[i]=stabilized[i-1]+.20*delta*min(1.,40./max(length,1e-6))
    out[:,:,:2]=points[:,:,:2]-stabilized[:,None,:]+target
    return out,stabilized,mode

def smooth(points,names,fps=30000/1001):
    """One Euro-style causal adaptive low-pass. No missing values fabricated.
    One sample after any dropout starts a fresh state to avoid stale-coordinate jumps.
    """
    dt=1/fps
    out=points.copy()
    last=np.full((len(names),2),np.nan);prev_raw=last.copy();dprev=np.zeros_like(last)
    base=np.array([2.4 if n.startswith(('front_','back_left_','back_right_')) else 1.8 if n in ('nose','neck_base','neck_end','throat_base','throat_end') or 'eye' in n or 'ear' in n else 1.5 for n in names])
    beta=np.array([.020 if n.startswith(('front_','back_left_','back_right_')) else .016 for n in names])
    ad=1/(1+1/(2*np.pi*1.2*dt))
    for t,p in enumerate(points):
        ok=present(p);pair=ok&np.isfinite(last).all(-1)
        fresh=ok&~pair
        last[fresh]=p[fresh,:2];dprev[fresh]=0
        dx=(p[pair,:2]-prev_raw[pair])/dt
        dprev[pair]=ad*dx+(1-ad)*dprev[pair]
        cutoff=np.clip(base[pair]+beta[pair]*np.linalg.norm(dprev[pair],axis=-1),1.,12.)
        alpha=1/(1+1/(2*np.pi*cutoff*dt))
        last[pair]=alpha[:,None]*p[pair,:2]+(1-alpha[:,None])*last[pair]
        out[t,ok,:2]=last[ok]
        last[~ok]=np.nan;dprev[~ok]=0;prev_raw[ok]=p[ok,:2];prev_raw[~ok]=np.nan
    return out

def stats(p,boxes,names):
    visible=present(p)&np.array(['antler' not in n for n in names])
    both=visible[1:]&visible[:-1];speed=np.linalg.norm(p[1:,:,:2]-p[:-1,:,:2],axis=-1)
    boxw=boxes[1:,2,None]
    # Same scale-normalized displacement metric as earlier experiment. It is NOT GT accuracy.
    j=both&(speed>.10*boxw)
    vels=p[1:,:,:2]-p[:-1,:,:2]
    acc=np.linalg.norm(vels[1:]-vels[:-1],axis=-1)
    three=visible[2:]&visible[1:-1]&visible[:-2]
    return dict(mean_points=float(visible.sum(-1).mean()),missing_rate=float(1-visible.sum()/(len(p)*35)),
                large_jumps=int(j.sum()),adjacent_pairs=int(both.sum()),large_jump_rate=float(j.sum()/max(1,both.sum())),
                median_step_px=float(np.median(speed[both])) if both.any() else None,
                median_second_difference_px=float(np.median(acc[three])) if three.any() else None)
def main():
    with np.load(BASE.parent/'results/coordinates_5methods.npz') as d:
        E=d['E_anatomy_adaptive_fusion'];boxes=d['boxes'];names=d['names']
    t=time.perf_counter();F,anchors,modes=normalize(E,boxes,names);tf=time.perf_counter()-t
    t=time.perf_counter();G=smooth(F,names);tg=time.perf_counter()-t
    assert np.array_equal(present(E),present(F)) and np.array_equal(present(F),present(G))
    np.savez_compressed(BASE/'fg_coordinates.npz',E=E,F=F,G=G,anchors=anchors,modes=modes,boxes=boxes,names=names)
    result={'frames':len(E),'anchor_mode_counts':{x:modes.count(x) for x in sorted(set(modes))},'F_ms_per_frame':tf/len(E)*1000,'G_ms_per_frame':tg/len(E)*1000,
            'methods':{k:stats(p,boxes,names) for k,p in [('E',E),('F',F),('G',G)]}}
    (BASE/'fg_metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
