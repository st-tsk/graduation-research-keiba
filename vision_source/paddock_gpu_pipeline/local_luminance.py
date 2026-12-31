"""Mask-aware signed multiscale local relative luminance (Retinex-inspired).
Computational visualization from measured pixels, not recovered illumination.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
SCALES=np.array([.04,.12,.28],dtype=float)
WEIGHTS=np.array([.25,.35,.40],dtype=float)
EPS=1e-6
CMAP=LinearSegmentedColormap.from_list('relative_luminance',['#123c9c','#699dd7','#f0f0ed','#e88a69','#b3202e'],N=256)
DISPLAY_LIMIT=1.5

def linear_luminance(rgb):
    s=rgb.astype(np.float32)/255
    linear=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
    return linear @ np.array([.2126,.7152,.0722],np.float32)

def local_maps(y,mask,body_length):
    if y.shape!=mask.shape or not np.any(mask) or body_length<=0:raise ValueError('invalid inputs')
    m=mask.astype(np.float32)
    maps=[]
    for sigma in SCALES*body_length:
        num=gaussian_filter(y*m,sigma,mode='constant',cval=0)
        den=gaussian_filter(m,sigma,mode='constant',cval=0)
        mean=np.divide(num,den,out=np.zeros_like(num),where=den>EPS)
        d=np.log((y+EPS)/(mean+EPS))
        maps.append(np.where(mask,d,np.nan).astype(np.float32))
    stack=np.stack(maps)
    combined=np.sum(stack*WEIGHTS[:,None,None],axis=0).astype(np.float32)
    return stack,combined

def heatmap(values,mask,limit=DISPLAY_LIMIT):
    image=(CMAP(np.nan_to_num(np.clip(values/limit*.5+.5,0,1),nan=.5))[...,:3]*255+.5).astype(np.uint8)
    image[~mask]=0
    return image

def export(original,mask_file,scale,output):
    rgb=np.array(Image.open(original).convert('RGB'))
    mask=np.array(Image.open(mask_file).convert('L'))>=128
    if mask.shape!=rgb.shape[:2]:raise ValueError('image/mask size mismatch')
    y=linear_luminance(rgb)
    maps,combined=local_maps(y,mask,scale)
    output.mkdir(parents=True,exist_ok=True)
    Image.fromarray(heatmap(combined,mask)).save(output/'local_relative_luminance.png')
    for i,a in enumerate(maps):
        Image.fromarray(heatmap(a,mask)).save(output/f'scale_{i+1}.png')
    np.save(output/'local_relative_luminance.npy',combined)
    np.savez_compressed(output/'individual_scales.npz',fields=maps)
    v=combined[mask]
    stats={'body_scale_px':float(scale),'gaussian_sigma_px':(SCALES*scale).tolist(),'weights':WEIGHTS.tolist(),'display_limit_log_ratio':DISPLAY_LIMIT,'median':float(np.median(v)),'p05':float(np.percentile(v,5)),'p95':float(np.percentile(v,95)),'clip_low_fraction':float(np.mean(v<-DISPLAY_LIMIT)),'clip_high_fraction':float(np.mean(v>DISPLAY_LIMIT)),'valid_pixels':int(mask.sum()),'invalid_pixels':'NaN in array; black outside mask in PNG'}
    (output/'local_luminance_metadata.json').write_text(json.dumps(stats,indent=2))
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--mask',type=Path,required=True);p.add_argument('--body-length-px',type=float,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();print(export(a.original,a.mask,a.body_length_px,a.out))
