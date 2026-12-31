"""Extract the visible horse from exactly one selected still.
Use an automatic instance-mask guide or a manually reviewed binary guide.
GrabCut refines only a narrow boundary band (same method as approved trial).
"""
from __future__ import annotations
import argparse,json,os
from pathlib import Path
import cv2,numpy as np

def auto_guide(img,box=None,threads=4):
 import torch
 from torchvision.models.detection import maskrcnn_resnet50_fpn_v2,MaskRCNN_ResNet50_FPN_V2_Weights
 torch.set_num_threads(threads);weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
 device=os.environ.get("PADDOCK_DEVICE","cpu")
 model=maskrcnn_resnet50_fpn_v2(weights=weights).to(device).eval()
 cats=weights.meta['categories'];horse=cats.index('horse');person=cats.index('person')
 rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
 with torch.inference_mode():
  x=torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255
  pred={k:v.detach().cpu() for k,v in model([x.to(device)])[0].items()}
 labels=pred['labels'].numpy();scores=pred['scores'].numpy();boxes=pred['boxes'].numpy()
 c=np.flatnonzero((labels==horse)&(scores>=.45))
 if not len(c):raise RuntimeError('No horse instance above threshold')
 def iou(r):
  x,y,w,h=box; a=np.array([x,y,x+w,y+h])
  inter=np.maximum(0,np.minimum(a[2:],r[2:])-np.maximum(a[:2],r[:2])).prod()
  return inter/(w*h+(r[2:]-r[:2]).prod()-inter+1e-8)
 if box is None:k=int(c[np.argmax(scores[c])])
 else:k=int(max(c,key=lambda i:float(scores[i])*.3+.7*iou(boxes[i])))
 m=pred['masks'][k,0].numpy()
 mask=m>=.5
 # Remove high-confidence handler pixels only when horse prediction is uncertain.
 # This does not recreate any occluded anatomy.
 for j in np.flatnonzero((labels==person)&(scores>=.7)):
  person_prob=pred['masks'][j,0].numpy()
  mask&=~((person_prob>.80)&(m<.85))
 return mask.astype(np.uint8)*255, {'method':'Mask R-CNN ResNet50 FPN V2 COCO horse instance','horse_score':float(scores[k]),'bbox_xyxy':boxes[k].tolist()}

def refine(img,mask):
 mask=np.where(mask>127,255,0).astype(np.uint8)
 if mask.shape!=img.shape[:2] or not mask.any() or np.all(mask):raise ValueError('invalid guide mask')
 kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
 inner=cv2.erode(mask,kernel);outer=cv2.dilate(mask,kernel)
 if not inner.any():raise ValueError('guide is too thin')
 seed=np.full(mask.shape,cv2.GC_BGD,np.uint8)
 seed[outer>0]=cv2.GC_PR_BGD;seed[mask>0]=cv2.GC_PR_FGD;seed[inner>0]=cv2.GC_FGD
 bg=np.zeros((1,65),np.float64);fg=np.zeros((1,65),np.float64)
 cv2.setRNGSeed(123);cv2.grabCut(img,seed,None,bg,fg,4,cv2.GC_INIT_WITH_MASK)
 result=np.where((seed==cv2.GC_FGD)|(seed==cv2.GC_PR_FGD),255,0).astype(np.uint8)
 n,labels,stat,_=cv2.connectedComponentsWithStats(result)
 for j in range(1,n):
  if stat[j,cv2.CC_STAT_AREA]<40:result[labels==j]=0
 return result

def outline(mask):
 c,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
 line=np.zeros_like(mask);cv2.drawContours(line,c,-1,255,2,cv2.LINE_AA);return line

def normalized(mask,shape=(300,440)):
 x,y,w,h=cv2.boundingRect(mask)
 if not w or not h:raise ValueError('empty mask')
 H,W=shape;s=min((H-32)/h,(W-32)/w);nw,nh=round(w*s),round(h*s)
 dst=np.zeros(shape,np.uint8);top=H-17-nh;left=(W-nw)//2
 dst[top:top+nh,left:left+nw]=cv2.resize(mask[y:y+h,x:x+w],(nw,nh),interpolation=cv2.INTER_NEAREST)
 return dst

def export(img,mask,out):
 out.mkdir(exist_ok=True,parents=True)
 line=outline(mask);overlay=img.copy();overlay[line>0]=(35,240,255)
 rgba=cv2.cvtColor(img,cv2.COLOR_BGR2BGRA);rgba[:,:,3]=mask;rgba[mask==0,:3]=0
 nm=normalized(mask)
 for name,a in [('original.png',img),('mask.png',mask),('outline.png',line),('overlay.png',overlay),('transparent.png',rgba),('normalized_mask.png',nm),('normalized_outline.png',outline(nm))]:
  if not cv2.imwrite(str(out/name),a):raise IOError(name)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--frame',required=True,type=Path);ap.add_argument('--out',required=True,type=Path)
 group=ap.add_mutually_exclusive_group(required=True);group.add_argument('--guide-mask',type=Path);group.add_argument('--approved-mask',type=Path);group.add_argument('--auto-guide',action='store_true')
 ap.add_argument('--selection',type=Path);ap.add_argument('--threads',type=int,default=4)
 a=ap.parse_args();cv2.setNumThreads(a.threads)
 img=cv2.imread(str(a.frame))
 if img is None:raise IOError(a.frame)
 box=None
 if a.selection:box=json.loads(a.selection.read_text())['best']['bbox_xywh']
 if a.approved_mask:
  mask=cv2.imread(str(a.approved_mask),0);meta={'method':'previously reviewed mask, reused without modification'}
 else:
  if a.auto_guide: guide,meta=auto_guide(img,box,a.threads)
  else:guide=cv2.imread(str(a.guide_mask),0);meta={'method':'manually reviewed guide'}
  if guide is None:raise IOError('invalid guide')
  mask=refine(img,guide);meta['refinement']='GrabCut four iterations, 11x11 boundary uncertainty'
  a.out.mkdir(exist_ok=True,parents=True);cv2.imwrite(str(a.out/'guide_mask.png'),guide)
 if mask is None or mask.shape!=img.shape[:2] or not mask.any():raise RuntimeError('mask invalid')
 export(img,mask,a.out);(a.out/'mask_metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
 print(meta)
if __name__=='__main__':main()
