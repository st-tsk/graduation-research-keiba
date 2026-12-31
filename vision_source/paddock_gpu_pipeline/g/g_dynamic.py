"""G+ : causal dynamic motion guard BEFORE the original G low-pass.

Input: one frame of F torso-relative coordinates, (N,3), bbox xywh.
Output: G+ display coordinates, guard corrections and corrected pre-filter F.
No future frames, no new points on missing measurements; confidence is retained
as the source confidence only (not accuracy of corrected coordinate).
"""
from collections import deque
import numpy as np

class DynamicGuard:
    def __init__(self, names, fps=30000/1001, history=15, strength=1.0):
        self.names=list(names); self.n=len(names)
        self.dt=1/float(fps)
        if not np.isfinite(self.dt) or self.dt<=0 or not 0.5<=strength<=2:
            raise ValueError('fps>0, strength ∈ [0.5,2]')
        self.strength=float(strength)
        self.history=int(history)
        # Normalized per-30fps displacement; not physiological thresholds.
        self.floor=np.empty(self.n); self.ceiling=np.empty(self.n); self.speed_cap=np.empty(self.n)
        for i,n in enumerate(names):
            if n.endswith('_paw'): v=(.035,.080,.085)
            elif n.startswith(('front_','back_left_','back_right_')) or n=='tail_end': v=(.027,.070,.075)
            elif n in ('back_base','back_middle','back_end','body_middle_left','body_middle_right','belly_bottom','tail_base'): v=(.014,.040,.040)
            else: v=(.022,.060,.060)
            self.floor[i],self.ceiling[i],self.speed_cap[i]=v
        self.prev=np.full((self.n,2),np.nan)
        self.v=np.zeros((self.n,2)); self.age=np.zeros(self.n,int)
        self.residuals=[deque(maxlen=self.history) for _ in names]
        self.width=None

    def __call__(self, f, bbox):
        a=np.asarray(f); result=a.copy()
        valid=np.isfinite(a).all(-1)
        b=np.asarray(bbox if bbox is not None else [np.nan]*4)
        if np.isfinite(b).all() and b[2]>0:
            self.width=float(b[2])
        w=self.width or 600.
        frame_scale=np.clip(30*self.dt,.25,4.)
        scale=w*frame_scale*self.strength
        altered=np.zeros(self.n,bool); residual=np.full(self.n,np.nan); limits=residual.copy()
        for i in range(self.n):
            if not valid[i]:
                self.prev[i]=np.nan; self.v[i]=0; self.age[i]=0; self.residuals[i].clear()
                continue
            z=a[i,:2].astype(float)
            if self.age[i]==0:
                q=z; self.v[i]=0
            else:
                prior=self.prev[i]; predicted=prior+self.v[i] if self.age[i]>=2 else prior
                r=z-predicted; rnorm=np.linalg.norm(r)
                floor=self.floor[i]; ceiling=self.ceiling[i]
                if self.age[i]>=2:
                    if len(self.residuals[i])>=5:
                        recent=np.asarray(self.residuals[i])
                        median=np.median(recent)
                        mad=np.median(np.abs(recent-median))
                        adaptive=median+4.0*1.4826*mad
                    else: adaptive=floor
                    gate=scale*np.clip(adaptive,floor,ceiling)
                else:
                    gate=scale*self.speed_cap[i]
                residual[i]=rnorm;limits[i]=gate
                q=predicted+r*min(1.,gate/max(rnorm,1e-12))
                # Limit per-frame displacement separately to contain runaway prediction.
                step=q-prior; length=np.linalg.norm(step)
                speed_limit=scale*self.speed_cap[i]
                q=prior+step*min(1.,speed_limit/max(length,1e-12))
                changed=np.linalg.norm(q-z)>1e-5
                altered[i]=changed
                # Do not let isolated outliers inflate the adaptive innovation gate.
                if self.age[i]>=2 and not changed:
                    self.residuals[i].append(rnorm/max(w*frame_scale,1e-12))
                dv=q-prior
                self.v[i]=dv if self.age[i]==1 else .55*dv+.45*self.v[i]
            self.prev[i]=q; self.age[i]+=1; result[i,:2]=q
        return result,altered,residual,limits

class OriginalGSmoother:
    """Original G filter, same coefficients and missing-state reset as g_stream.py."""
    def __init__(self,names,fps):
        self.dt=1/float(fps)
        self.last=np.full((len(names),2),np.nan);self.prev_raw=self.last.copy();self.dprev=np.zeros_like(self.last)
        self.base=np.array([2.4 if n.startswith(('front_','back_left_','back_right_')) else 1.8 if n in ('nose','neck_base','neck_end','throat_base','throat_end') or 'eye' in n or 'ear' in n else 1.5 for n in names])
        self.beta=np.array([.020 if n.startswith(('front_','back_left_','back_right_')) else .016 for n in names])
        self.ad=1/(1+1/(2*np.pi*1.2*self.dt))
    def __call__(self,p):
        G=p.copy();ok=np.isfinite(p).all(-1)
        pair=ok&np.isfinite(self.last).all(-1);fresh=ok&~pair
        self.last[fresh]=p[fresh,:2];self.dprev[fresh]=0
        dx=(p[pair,:2]-self.prev_raw[pair])/self.dt
        self.dprev[pair]=self.ad*dx+(1-self.ad)*self.dprev[pair]
        cutoff=np.clip(self.base[pair]+self.beta[pair]*np.linalg.norm(self.dprev[pair],axis=-1),1.,12.)
        alpha=1/(1+1/(2*np.pi*cutoff*self.dt))
        self.last[pair]=alpha[:,None]*p[pair,:2]+(1-alpha[:,None])*self.last[pair]
        G[ok,:2]=self.last[ok];self.last[~ok]=np.nan;self.dprev[~ok]=0
        self.prev_raw[ok]=p[ok,:2];self.prev_raw[~ok]=np.nan
        return G

class GPlus:
    def __init__(self,names,fps=30000/1001,strength=1.0):
        self.guard=DynamicGuard(names,fps,strength=strength)
        self.smoother=OriginalGSmoother(names,fps)
    def __call__(self,f,bbox):
        corrected,changed,residual,limits=self.guard(f,bbox)
        return self.smoother(corrected),corrected,changed,residual,limits
