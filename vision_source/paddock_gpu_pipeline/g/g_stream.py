"""Causal G, equivalent to original normalize_smooth.normalize + smooth."""
import numpy as np
from normalize_smooth import ROOTS, present


class GStream:
    """One frame per call. Input E pose (39,3), bbox (x,y,w,h) or None."""
    def __init__(self, names, fps=30000/1001, target=(650., 275.)):
        self.names=list(names)
        self.target=np.asarray(target, dtype=float)
        self.inds=np.array([self.names.index(k) for k in ROOTS])
        self.offsets=np.full((len(self.inds),2),np.nan)
        self.last_anchor=None
        self.last_box=None
        self.stabilized=None
        self.dt=1/float(fps)
        self.last=np.full((len(names),2),np.nan)
        self.prev_raw=self.last.copy()
        self.dprev=np.zeros_like(self.last)
        self.base=np.array([2.4 if n.startswith(('front_','back_left_','back_right_')) else
           1.8 if n in ('nose','neck_base','neck_end','throat_base','throat_end') or 'eye' in n or 'ear' in n else 1.5
           for n in names])
        self.beta=np.array([.020 if n.startswith(('front_','back_left_','back_right_')) else .016 for n in names])
        self.ad=1/(1+1/(2*np.pi*1.2*self.dt))

    def __call__(self, p, box):
        # F: only previous and current torso landmarks; same arithmetic as original.
        b=np.asarray(box if box is not None else [np.nan]*4)
        v=present(p[self.inds])
        q=p[self.inds,:2].astype(float)
        bvalid=np.isfinite(b).all()
        bctr=b[:2]+b[2:]/2 if bvalid else None
        width=b[2] if bvalid else 600.
        if self.last_anchor is None:
            anchor=np.median(q[v],axis=0) if v.any() else (bctr.copy() if bvalid else self.target.copy())
            mode='init'
        else:
            shift=bctr-self.last_box if bctr is not None and self.last_box is not None else np.zeros(2)
            shift=np.clip(shift,-.15*width,.15*width)
            predict=self.last_anchor+shift
            known=v&np.isfinite(self.offsets).all(-1)
            if known.sum()>=2:
                votes=q[known]-self.offsets[known]
                median=np.median(votes,axis=0)
                consistent=np.linalg.norm(votes-median,axis=1)<=max(12.,.08*width)
                if consistent.sum()>=2:
                    estimate=np.median(votes[consistent],axis=0)
                    delta=estimate-predict
                    length=np.linalg.norm(delta)
                    limit=max(12.,.05*width)
                    if length>limit: estimate=predict+delta*limit/length
                    anchor=.85*estimate+.15*predict
                    mode='torso_votes'
                else:
                    anchor=predict; mode='bbox_fallback'
            else:
                anchor=predict; mode='bbox_fallback'
        new=v&~np.isfinite(self.offsets).all(-1)
        if mode in ('init','torso_votes') or not np.isfinite(self.offsets).any():
            self.offsets[new]=q[new]-anchor
        self.last_anchor=anchor.copy()
        if bctr is not None: self.last_box=bctr.copy()
        if self.stabilized is None:
            self.stabilized=anchor.copy()
        else:
            delta=anchor-self.stabilized
            length=np.linalg.norm(delta)
            self.stabilized=self.stabilized+.20*delta*min(1.,40./max(length,1e-6))
        F=p.copy()
        F[:,:2]=p[:,:2]-self.stabilized+self.target

        # G: One Euro-style adaptive low pass. Missing observations reset state.
        G=F.copy()
        ok=present(F)
        pair=ok&np.isfinite(self.last).all(-1)
        fresh=ok&~pair
        self.last[fresh]=F[fresh,:2]
        self.dprev[fresh]=0
        dx=(F[pair,:2]-self.prev_raw[pair])/self.dt
        self.dprev[pair]=self.ad*dx+(1-self.ad)*self.dprev[pair]
        cutoff=np.clip(self.base[pair]+self.beta[pair]*np.linalg.norm(self.dprev[pair],axis=-1),1.,12.)
        alpha=1/(1+1/(2*np.pi*cutoff*self.dt))
        self.last[pair]=alpha[:,None]*F[pair,:2]+(1-alpha[:,None])*self.last[pair]
        G[ok,:2]=self.last[ok]
        self.last[~ok]=np.nan
        self.dprev[~ok]=0
        self.prev_raw[ok]=F[ok,:2]
        self.prev_raw[~ok]=np.nan
        return G,F,self.stabilized.copy(),mode
