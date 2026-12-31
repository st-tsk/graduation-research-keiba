from pathlib import Path
import sys, json, numpy as np, cv2, torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2,MaskRCNN_ResNet50_FPN_V2_Weights
from phase_select import select
import argparse,hashlib,os
from extract_contour import refine,export
ap=argparse.ArgumentParser(description="Reference-free hind-leg phase and visible contour")
ap.add_argument("--video",type=Path,required=True)
ap.add_argument("--cache",type=Path,required=True)
ap.add_argument("--out",type=Path,required=True)
ap.add_argument("--stride",type=int,default=3)
ap.add_argument("--direction",choices=["left","right"],default="left")
args=ap.parse_args()
if args.out.exists() and any(args.out.iterdir()):ap.error("use a new empty output folder")
args.out.mkdir(parents=True,exist_ok=True)
P=args.out
with args.video.open("rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
if str(np.load(args.cache)["source_sha256"])!=sha:raise ValueError("cache belongs to a different video")
cap=cv2.VideoCapture(str(args.video))
width,height,fps,n=[cap.get(x) for x in [cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FPS,cv2.CAP_PROP_FRAME_COUNT]]
cap.release()
if args.stride<1 or fps<=0 or len(np.load(args.cache)["raw"])!=round(n):raise ValueError("video/cache mismatch")
side=args.direction
direction=1 if side=="left" else -1
cases=[(args.video.stem,args.video,args.cache)]
torch.set_num_threads(4);cv2.setNumThreads(4)
device=os.environ.get('PADDOCK_DEVICE','cuda')
if device not in ('cpu','cuda'):raise ValueError('PADDOCK_DEVICE must be cpu or cuda')
if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no automatic CPU fallback')
w=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
model=maskrcnn_resnet50_fpn_v2(weights=w,min_size=640,max_size=1024).to(device).eval()
cats=w.meta['categories']; horse,person=cats.index('horse'),cats.index('person')
def infer(img,box):
 rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
 with torch.inference_mode():
  pred=model([torch.from_numpy(rgb.copy()).permute(2,0,1).to(device,dtype=torch.float32)/255])[0]
  pred={k:v.detach().cpu() for k,v in pred.items()}
 labels=pred['labels'].numpy();scores=pred['scores'].numpy();boxes=pred['boxes'].numpy()
 c=np.flatnonzero((labels==horse)&(scores>=.45))
 if not len(c):return None
 x,y,bw,bh=box;a=np.array([x,y,x+bw,y+bh])
 def iou(r):
  inter=np.maximum(0,np.minimum(a[2:],r[2:])-np.maximum(a[:2],r[:2])).prod()
  return inter/(bw*bh+(r[2:]-r[:2]).prod()-inter+1e-8)
 k=max(c,key=lambda j:.3*scores[j]+.7*iou(boxes[j]))
 prob=pred['masks'][k,0].numpy();people=np.zeros(prob.shape,np.float32)
 for j in np.flatnonzero((labels==person)&(scores>=.65)):
  people=np.maximum(people,pred['masks'][j,0].numpy())
 mask=(prob>=.5)&~((people>.80)&(prob<.85))
 return prob,people,mask.astype(np.uint8)*255,float(scores[k])
def around(arr,p,r):
 x,y=np.round(p).astype(int)
 return arr[max(0,y-r):y+r+1,max(0,x-r):x+r+1]
for h,(name,v,c) in enumerate(cases,1):
 results,(raw,boxes,*_)=select(c,stride=args.stride,fps=fps,side=side,limb='back',direction=direction,frame_size=(width,height))
 names=list(np.load(c)['names']);ii=[names.index('back_'+side+'_'+k) for k in ['thai','knee','paw']]
 cap=cv2.VideoCapture(str(v));rr=[]
 for r in results['midstance'][:3]:
  idx=r['frame'];cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,img=cap.read()
  if not ok:continue
  out=P/'candidates'/str(idx);out.mkdir(parents=True,exist_ok=True)
  pred=infer(img,boxes[r['sample']])
  if pred is None:continue
  prob,people,guide,horse_conf=pred
  pp=raw[r['sample'],ii,:2]
  # Pose landmark validity: sample around each point, not an anatomical hallucination.
  radius=max(4,round(boxes[r['sample'],2]*.014))
  horseness=[float(np.mean(around(prob,p,radius))) for p in pp]
  human=[float(np.mean(around(people,p,radius))) for p in pp]
  # Main focus is the detected paw. Do not use silhouette geometry as posture.
  quality_penalty=.28*human[2]+.22*human[1]+.20*(1-horseness[2])+.12*(1-horseness[1])+.06*human[0]
  # Other foreleg markers are quality checks, not pose-shape constraints.
  fids=[names.index(k) for k in ('front_left_knee','front_left_paw','front_right_knee','front_right_paw')]
  other=raw[r['sample'],fids,:2]
  front_person=[float(np.mean(around(people,q,radius))) for q in other if np.isfinite(q).all()]
  quality_penalty+=.10*float(np.mean(front_person)) if front_person else .10
  record={**r,'reference_event':'camera-facing hind hoof passing below upper-leg landmark, forward to backward','front_person_overlap':front_person,'horse_prob_at_leg':horseness,'person_prob_at_leg':human,'mask_score':horse_conf,'combined_score':float(r['score']+quality_penalty)}
  rr.append(record)
  cv2.imwrite(str(out/'guide.png'),guide)
  m=refine(img,guide);export(img,m,out)
  line=img.copy()
  for j in range(2):cv2.line(line,tuple(pp[j].astype(int)),tuple(pp[j+1].astype(int)),(0,255,255),3)
  for p in pp:cv2.circle(line,tuple(p.astype(int)),6,(0,255,255),-1)
  cv2.imwrite(str(out/'phase_markers.png'),line)
  (out/'metadata.json').write_text(json.dumps(record,indent=2))
  print(name,idx,'horse',np.round(horseness,2),'human',np.round(human,2),'score',round(record['combined_score'],3),flush=True)
 cap.release()
 rr.sort(key=lambda r:r['combined_score']);(P/'ranked.json').write_text(json.dumps(rr,indent=2))
 if rr:
  import shutil
  shutil.copytree(P/'candidates'/str(rr[0]['frame']),P/'selected')
  (P/'selection.json').write_text(json.dumps({'accepted':True,'best':rr[0],'status':'requires_visible_contour_review'},indent=2))
 else:
  (P/'selection.json').write_text(json.dumps({'accepted':False,'status':'no_valid_event'},indent=2))
 print(name,'best',rr[0] if rr else None,flush=True)
