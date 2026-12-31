"""SuperAnimal anatomical keypoints + actual sparse pyramidal Lucas–Kanade tracking.

All 39 fixed landmark IDs remain in the array. Every non-keyframe uses image
motion, not independent pose inference or averaging of pose coordinates.
"""
from __future__ import annotations
import argparse, json, math, os, time
from pathlib import Path
import numpy as np
from generate import Inference, NAMES, generate

def valid(points, width, height):
    return (np.isfinite(points).all(axis=1) & (points[:,0]>=0) &
            (points[:,0]<width) & (points[:,1]>=0) & (points[:,1]<height) & (points[:,2]>=0))

def optical_flow(old_gray,new_gray,xy,fb_threshold=2.0,max_step=70.,photo_threshold=25.):
    """One actual LK forward pass and a backward check; no coordinate guesses."""
    import cv2
    xy=np.asarray(xy,np.float32).reshape(-1,2)
    output=np.full_like(xy,np.nan); ok=np.zeros(len(xy),bool); error=np.full(len(xy),np.inf,np.float32)
    if not len(xy):return output,ok,error
    kw=dict(winSize=(25,25),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01),minEigThreshold=1e-4)
    p0=xy.reshape(-1,1,2)
    p1,s1,phot=cv2.calcOpticalFlowPyrLK(old_gray,new_gray,p0,None,**kw)
    if p1 is None:return output,ok,error
    good=(s1.reshape(-1)>0)&np.isfinite(p1.reshape(-1,2)).all(axis=1)
    idx=np.flatnonzero(good)
    if not len(idx):return output,ok,error
    back,s2,_=cv2.calcOpticalFlowPyrLK(new_gray,old_gray,p1[idx],None,**kw)
    if back is None:return output,ok,error
    dest=p1.reshape(-1,2)[idx];fb=np.linalg.norm(back.reshape(-1,2)-xy[idx],axis=1)
    error[idx]=fb
    step=np.linalg.norm(dest-xy[idx],axis=1)
    h,w=new_gray.shape[:2]
    accepted=(s2.reshape(-1)>0)&np.isfinite(fb)&(fb<=fb_threshold)&(step<=max_step)&(phot.reshape(-1)[idx]<=photo_threshold)&(dest[:,0]>=0)&(dest[:,0]<w)&(dest[:,1]>=0)&(dest[:,1]<h)
    final=idx[accepted]
    ok[final]=True;output[final]=dest[accepted]
    return output,ok,error

class PoseTracker:
    def __init__(self, estimator, interval=10, seed_score=.30, refresh_score=.55, fb_threshold=2., max_step=70.,
                 max_correction=8., gate=30., retry=4, include_antlers=True):
        self.estimator=estimator
        self.edges=estimator.edges;self.interval=interval;self.seed_score=seed_score;self.refresh_score=refresh_score
        self.fb_threshold=fb_threshold;self.max_step=max_step;self.max_correction=max_correction;self.gate=gate;self.retry=retry
        self.allow=np.array([include_antlers or "antler" not in n for n in NAMES])
        self.points=np.full((39,3),np.nan,np.float32)
        self.prev_gray=None;self.frame=-1;self.last_detect=-interval;self.best_active=0
        self.records=[];self.coordinates=[];self.sources=[]
        self.stale=np.zeros(39,np.int32)
        self.det_calls=0
        self.bbox=None
        self.last_anchor=np.full(39,-1000,np.int32)
        self.core=np.array([NAMES.index(n) for n in ("neck_end","back_base","back_middle","back_end","body_middle_left","body_middle_right","belly_bottom")])

    def __call__(self,rgb):
        import cv2
        self.frame+=1
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        h,w=gray.shape[:2]
        prev=self.points.copy()
        result=np.full((39,3),np.nan,np.float32)
        source=np.zeros(39,np.uint8) # 0 absent, 1 optical flow, 2 pose seed/reseed, 3 optical flow + bounded anchor correction
        tracked=0;lost=0;fb_values=[]
        if self.prev_gray is not None:
            idx=np.flatnonzero(valid(prev,w,h)&self.allow)
            loc,ok,fb=optical_flow(self.prev_gray,gray,prev[idx,:2],self.fb_threshold,self.max_step)
            chosen=idx[ok]
            result[chosen,:2]=loc[ok]
            # Keep the last anchor's pose confidence as an anchor reliability tag, not a new model score.
            result[chosen,2]=prev[chosen,2]
            source[chosen]=1
            tracked=len(chosen);lost=len(idx)-tracked
            fb_values=fb[ok].tolist()
            if self.bbox is not None and len(chosen):
                # Shift the horse region with robust actual flow of the torso, not the background.
                core=np.intersect1d(chosen,self.core)
                use=core if len(core)>=2 else chosen
                shift=np.median(result[use,:2]-prev[use,:2],axis=0)
                self.bbox[:2]+=np.clip(shift,-35,35)
            # A stale point has not been confirmed by a nearby anatomical anchor.
            expired=(self.frame-self.last_anchor)>24
            result[expired]=np.nan;source[expired]=0
        active=int(valid(result,w,h).sum())
        # Regular anchor frames bound drift; a failed track is re-seeded only at eligible frames.
        detect=(self.frame==0 or self.frame-self.last_detect>=self.interval or
                (active<max(12,math.ceil(self.best_active*.75)) and self.frame-self.last_detect>=self.retry))
        if detect:
            self.last_detect=self.frame;self.det_calls+=1
            pose=np.asarray(self.estimator(rgb),np.float32)
            pv=valid(pose,w,h)&self.allow&(pose[:,2]>=self.seed_score)
            new_box=getattr(self.estimator,"last_bbox",None)
            if new_box is not None:
                self.bbox=np.asarray(new_box,dtype=float).copy()
            if self.bbox is not None:
                x,y,bw,bh=self.bbox
                padx,pady=.07*bw,.08*bh
                near=lambda a:(a[:,0]>=x-padx)&(a[:,0]<=x+bw+padx)&(a[:,1]>=y-pady)&(a[:,1]<=y+bh+pady)
                pv &= near(pose)
                outside=~near(result)&(source>0)
                result[outside]=np.nan;source[outside]=0
            for j in np.flatnonzero(pv):
                if source[j]==0:
                    result[j]=pose[j];source[j]=2;self.stale[j]=0;self.last_anchor[j]=self.frame
                elif pose[j,2]>=self.refresh_score:
                    delta=pose[j,:2]-result[j,:2]
                    distance=float(np.linalg.norm(delta))
                    if distance<=self.gate:
                        # Optical flow remains the primary position. Small periodic correction,
                        # not frame-wise averaging, to limit gradual drift from the visual anchor.
                        result[j,:2]+=delta*min(.55,self.max_correction/max(distance,1e-6))
                        result[j,2]=pose[j,2];source[j]=3;self.stale[j]=0;self.last_anchor[j]=self.frame
                    elif pose[j,2]>=.75:
                        # Strong, in-region pose anchor disagrees: report as re-seeded,
                        # rather than letting LK follow a wrong surface indefinitely.
                        result[j]=pose[j];source[j]=2;self.stale[j]=0;self.last_anchor[j]=self.frame
                    else:
                        result[j]=np.nan;source[j]=0
            self.best_active=max(self.best_active,int(pv.sum()))
        if self.bbox is not None:
            x,y,bw,bh=self.bbox
            inside=(result[:,0]>=x-.10*bw)&(result[:,0]<=x+1.10*bw)&(result[:,1]>=y-.10*bh)&(result[:,1]<=y+1.10*bh)
            result[~inside]=np.nan;source[~inside]=0
        self.points=result;self.prev_gray=gray
        count=int(valid(result,w,h).sum())
        self.records.append(dict(frame=self.frame,detected=bool(detect),tracked=tracked,lost=lost,
                                 seeded=int((source==2).sum()),corrected=int((source==3).sum()),
                                 visible=count,fb_median=float(np.median(fb_values)) if fb_values else None))
        self.coordinates.append(result.copy());self.sources.append(source.copy())
        return result

def main():
    p=argparse.ArgumentParser(description="SuperAnimal + CPU optical-flow marker tracking")
    p.add_argument("input",type=Path);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model",choices=["rtmpose_s","hrnet_w32"],default="rtmpose_s")
    p.add_argument("--threads",type=int,default=min(4,os.cpu_count() or 1))
    p.add_argument("--interval",type=int,default=10,help="最大姿勢再検出間隔（フレーム）")
    p.add_argument("--seed-score",type=float,default=.30)
    p.add_argument("--no-antlers",action="store_true",help="馬に存在しない角4点を欠損扱いにする（IDは維持）")
    p.add_argument("--overwrite",action="store_true");p.add_argument("--data",type=Path,help="任意の追跡結果npz")
    a=p.parse_args()
    if a.threads<1 or a.interval<2 or not 0<=a.seed_score<=1:p.error("設定値が不正です")
    if a.input.is_dir():p.error("追跡CLIは1本の動画を指定してください。")
    if a.data:
        if a.data.suffix.lower()!=".npz":p.error("--dataの拡張子は.npz")
        if a.data.resolve() in (a.input.resolve(),a.output.resolve()):p.error("別のデータパスを指定")
        if a.data.exists() and not a.overwrite:p.error("データファイルが既にあります")
    est=Inference(a.model,a.threads,.20)
    import cv2
    cv2.setNumThreads(a.threads)
    tr=PoseTracker(est,interval=a.interval,seed_score=a.seed_score,include_antlers=not a.no_antlers)
    result=generate(a.input,a.output,tr,overwrite=a.overwrite)
    records=tr.records
    stats=dict(result,pose_inference_frames=tr.det_calls,
        optical_flow_steps=sum(r["tracked"] for r in records),
        reseeded=sum(r["seeded"] for r in records),bounded_corrections=sum(r["corrected"] for r in records),
        no_pose_frames=len(records)-tr.det_calls,mean_tracked_points=sum(r["tracked"] for r in records)/len(records))
    print(json.dumps(stats,ensure_ascii=False),flush=True)
    if a.data:
        a.data.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(a.data,coordinates=np.array(tr.coordinates),sources=np.array(tr.sources),
                            names=np.array(NAMES),records_json=json.dumps(records,ensure_ascii=False),stats_json=json.dumps(stats))
    return 0
if __name__=="__main__":raise SystemExit(main())
