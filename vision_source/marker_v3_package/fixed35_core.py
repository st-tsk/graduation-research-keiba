"""Fixed 35-point experimental causal postprocessing of saved G+ coordinates.
Startup calibration is buffered; thereafter at most 6 future frames are used (fixed-delay streaming).
Predictions are never labelled as observations. 2-D projected anatomy, not medical limits.
"""
from pathlib import Path
import numpy as np
import json, argparse
import warnings

# SuperAnimal original IDs are retained. Four antler IDs remain NaN.
PARENTS={20:None,19:20,21:19,22:20,23:22,16:19,15:16,17:15,18:17,
         10:15,5:10,0:10,1:0,2:1,3:1,4:1,11:10,12:11,6:5,7:6,
         24:19,25:24,26:25,27:19,28:27,29:28,31:20,33:31,30:33,
         32:20,34:32,35:34,36:21,37:21,38:21}
IDS=np.array(sorted(PARENTS)); ORDER=list(PARENTS)
# Projected lengths of limb segments only, wide tolerance for foreshortening.
LIMBS={25,26,28,29,33,30,34,35}
TORSO={19,20,21,22,36,37,38}
def limit(x,b):
    return x*min(1.,b/max(np.linalg.norm(x),1e-9))
def calibrate(a, width, reference=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med=np.nanmedian(a,axis=0)
    missing=IDS[~np.isfinite(med[IDS]).all(-1)]
    if len(missing):
        if reference is None:
            raise ValueError("startup requires reference when markers absent")
        ref,refwidth=reference
        # Estimate the reference translation from actual torso observations.
        torso=np.array([19,20,21,22,36,37,38])
        good=torso[np.isfinite(med[torso]).all(-1)]
        if len(good)<2:
            raise ValueError("not enough torso evidence for a 35-point initialization")
        scaled=ref*width/refwidth
        if np.isfinite(med[[19,20]]).all() and np.sign(med[20,0]-med[19,0]) != np.sign(ref[20,0]-ref[19,0]):
            scaled[:,0]*=-1
        shift=np.median(med[good]-scaled[good],axis=0)
        med[missing]=scaled[missing]+shift
    offsets={};lengths={}
    for i,p in PARENTS.items():
        if p is None: continue
        both=np.isfinite(a[:,i]).all(-1)&np.isfinite(a[:,p]).all(-1)
        v=a[both,i]-a[both,p]
        offsets[i]=np.median(v,axis=0) if len(v)>=3 else med[i]-med[p]
        l=np.linalg.norm(v,axis=1)
        lengths[i]=np.median(l) if len(l)>=3 else np.linalg.norm(offsets[i])
    return med,offsets,lengths
class Fixed35:
    def __init__(self,calibration,fps,width,reference=None):
        self.med,self.offset,self.length=calibrate(calibration,width,reference)
        self.fps=fps;self.w=width;self.q=None
        self.velocity=np.zeros((39,2));self.age=np.zeros(39,int)
        self.local={i:x.copy() for i,x in self.offset.items()}
        self.local_velocity={i:np.zeros(2) for i in self.offset}
        self.prev_obs=np.zeros(39,bool)
    def step(self,z,width,hint):
        obs=np.isfinite(z).all(-1)
        self.w=.93*self.w+.07*np.clip(width,.6*self.w,1.45*self.w)
        w=self.w*30/self.fps
        caps=np.array([(.022 if i in TORSO else .047 if i in LIMBS else .032)*w for i in range(39)])
        q=np.full((39,2),np.nan); corrected=np.zeros(39,bool)
        if self.q is None:
            for i,p in PARENTS.items():
                q[i]=z[i] if obs[i] else hint[i] if np.isfinite(hint[i]).all() else self.med[i] if p is None else q[p]+self.offset[i]
            self.q=q;self.prev_obs=obs;self.age[IDS]=(~obs[IDS]).astype(int)
            return q.copy(),obs.copy(),corrected
        prev=self.q
        for i,p in PARENTS.items():
            self.age[i]=0 if obs[i] else self.age[i]+1
            if obs[i]:
                target=z[i]
            elif np.isfinite(hint[i]).all():
                target=hint[i]
            else:
                target=prev[i]+self.velocity[i]*.35
                if p is not None:
                    parent_motion=q[p]-prev[p]
                    target=prev[i]+.55*parent_motion+.25*(self.velocity[i]-self.velocity[p])
                    a=min(.045,max(0.,(self.age[i]-8)*.002))
                    target=(1-a)*target+a*(q[p]+self.local[i])
            if p is not None and i in LIMBS and not obs[i]:
                delta=target-q[p];length=np.linalg.norm(delta);L=self.length[i]
                if L>5 and length>1e-6:
                    want=np.clip(length,.50*L,1.55*L)
                    target+=.45*(want-length)*delta/length
            # Smooth observations/predictions identically; reject jumps using speed and acceleration limits.
            dv=limit(.72*(target-prev[i]),caps[i])
            dv=limit(self.velocity[i]+limit(dv-self.velocity[i],caps[i]*.50),caps[i])
            q[i]=prev[i]+dv
            self.velocity[i]=dv
            if p is not None and obs[i] and obs[p] and np.linalg.norm(z[i]-q[i])<caps[i]:
                self.local[i]=.997*self.local[i]+.003*(z[i]-z[p])
            corrected[i]=obs[i] and np.linalg.norm(q[i]-z[i])>2.
        self.q=q;self.prev_obs=obs
        return q.copy(),obs.copy(),corrected
def run(z,boxes,fps,initial=45,lag=6,reference=None):
    width=float(np.nanmedian(boxes[:initial,2]))
    if not np.isfinite(width) or width<=0: raise ValueError("missing positive startup bbox width")
    tracker=Fixed35(z[:initial],fps,width,reference)
    observed=np.isfinite(z).all(-1); last=np.full(39,-1,int)
    rows=[]
    for t,(x,w) in enumerate(zip(z,boxes[:,2])):
        hint=np.full((39,2),np.nan)
        for i in IDS:
            if observed[t,i]:
                last[i]=t
                continue
            # A bounded lookahead is equivalent to a fixed-latency stream.
            candidates=np.flatnonzero(observed[t+1:min(t+lag+1,len(z)),i])
            if len(candidates):
                next_i=t+1+candidates[0]; prev_i=last[i]
                if prev_i>=0 and next_i-prev_i<=2*lag+1:
                    f=(t-prev_i)/(next_i-prev_i)
                    hint[i]=(1-f)*z[prev_i,i]+f*z[next_i,i]
                elif prev_i<0:
                    hint[i]=z[next_i,i]
        rows.append(tracker.step(x,w if np.isfinite(w) and w>0 else tracker.w,hint))
    return tuple(np.array(x) for x in zip(*rows))
