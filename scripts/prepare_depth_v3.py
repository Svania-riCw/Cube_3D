"""Reproducible 192px GLB views and optional, separate DA2-S teacher data."""
from pathlib import Path
import argparse, json, random, os, time
import numpy as np
import torch
from torch.nn import functional as F
import cv2
from train_tiny_depth_net import load_glb_point_cloud, render_views_gpu, glb_path_for_site, ROOT, CATALOG_PATH

SIZE=192
def render(out):
    # Test sites follow the original v2 holdout. Reserve another 8 for selection.
    sites=json.loads(CATALOG_PATH.read_text())
    ids=[s['id'] for s in sites if s['id']!=2]
    random.Random(42).shuffle(ids)
    groups={'test':ids[:26]+[2],'val':ids[26:34],'train':ids[34:]}
    (out/'split.json').write_text(json.dumps(groups))
    for split,indices in groups.items():
        n=10 if split!='train' else 64
        path=out/(split+'.npy')
        if path.exists(): continue
        arr=np.lib.format.open_memmap(out/(split+'.tmp'),mode='w+',dtype='uint8',shape=(len(indices)*n,4,SIZE,SIZE))
        for j,i in enumerate(indices):
            pts,col=load_glb_point_cloud(glb_path_for_site(sites[i]),220000)
            x,y=render_views_gpu(pts,col,n,random.Random(482+i),SIZE)
            arr[j*n:(j+1)*n]=np.rint(np.clip(np.concatenate([x,y],1),0,1)*255)
            if j%10==0: print(split,j,len(indices),time.ctime(),flush=True)
        arr.flush()
        del arr
        (out/(split+'.tmp')).rename(path)

def distill(out,source):
    from transformers import DepthAnythingForDepthEstimation
    model=DepthAnythingForDepthEstimation.from_pretrained(str(ROOT/'.cube-local/depth'),local_files_only=True).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    files=sorted(source.glob('train/*/*.JPEG'))
    assert len(files)>9000
    random.Random(42).shuffle(files)
    data=np.lib.format.open_memmap(out/'teacher.tmp',mode='w+',dtype='uint8',shape=(len(files),4,SIZE,SIZE))
    for i in range(0,len(files),16):
        batch=[]
        for f in files[i:i+16]:
            image=cv2.imread(str(f))
            batch.append(cv2.resize(image,(SIZE,SIZE),interpolation=cv2.INTER_AREA)[:,:,::-1])
        x=torch.from_numpy(np.stack(batch)).cuda().permute(0,3,1,2).float()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model(pixel_values=F.interpolate((x/255-mean)/std,(350,350),mode='bilinear',align_corners=False)).predicted_depth
        y=F.interpolate(pred[:,None].float(),(SIZE,SIZE),mode='bilinear',align_corners=False)
        lo,hi=torch.quantile(y.flatten(1),torch.tensor([.01,.99],device='cuda'),dim=1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        y=((y-lo)/(hi-lo).clamp_min(1e-6)).clamp(0,1)*255
        data[i:i+len(x)]=torch.cat([x,y],1).round().byte().cpu().numpy()
        if i%800==0: print('teacher',i,len(files),time.ctime(),flush=True)
    data.flush()
    del data
    (out/'teacher.tmp').rename(out/'teacher.npy')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--images',type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(.065)
    if a.images: distill(a.out,a.images)
    else: render(a.out)
