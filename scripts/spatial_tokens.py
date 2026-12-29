"""Extract Qwen features directly from videos. No YOLO, HSV, reference or scramble input."""
import argparse
import os
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from spatial_cpu import VisionReader
from vlm_corners import Corners
from live_qwen import decode_corners
from stream_cube import TARGET
from shared_camera_gpu import limit,usage

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.cube-local/cv3/spatial_pre'
WEIGHTS=ROOT/'models/cube_vlm'
TRAIN=(7,10,11,12,13)
VAL=(14,)
TEST=(15,17,18,19,20,21,22,23,24,25)
SHARDS=((7,18),(10,20),(11,22),(12,25),(13,21),(14,24),(15,19),(17,23))

class Encoder:
    def __init__(self,device='cuda',shared=None):
        self.device=device
        from copy import copy
        reader=copy(shared) if shared is not None else VisionReader(ROOT/'.cube-local/cv3/qwen')
        self.reader=reader
        self.dtype=torch.bfloat16 if device=='cuda' else torch.float32
        if shared is None:reader.visual.to(device=device,dtype=self.dtype)
        else:assert reader.visual.dtype==self.dtype and device=='cpu'
        reader.mean=reader.mean.to(device)
        reader.std=reader.std.to(device)
        self.head=Corners(5120).to(device).eval()
        self.head.load_state_dict(torch.load(WEIGHTS/'handheld/visual.pt',map_location=device,weights_only=True))

    @torch.inference_mode()
    def encode(self,images):
        r=self.reader
        n,d=images.shape[:2]
        r.h=r.w=d//32
        grid=torch.tensor([[1,d//16,d//16]],device=self.device).repeat(n,1)
        pixels=r.patchify(torch.from_numpy(images).to(self.device)).to(self.dtype)
        merged,stack=r.visual(pixels,grid_thw=grid)
        return torch.cat([stack[0],merged],-1).reshape(n,-1,5120)

    @torch.inference_mode()
    def detect(self,rgb):
        small=np.stack([cv2.resize(im,(320,320),interpolation=cv2.INTER_AREA) for im in rgb])
        rows=self.head.decode(self.head(self.encode(small))).cpu().numpy()
        for idx,(im,row) in enumerate(zip(rgb,rows)):
            for conf,ratio,q in decode_corners(row,im.shape):
                if ratio<.38: continue
                patch=cv2.warpPerspective(im,cv2.getPerspectiveTransform(q,TARGET),(96,96))
                yield idx,conf,ratio,q,patch

def frames(path,rate):
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():raise OSError('Cannot open recording')
    due=0
    try:
        while cap.grab():
            stamp=cap.get(cv2.CAP_PROP_POS_MSEC)
            if stamp<due:continue
            due=max(due+1000/rate,stamp)
            ok,im=cap.retrieve()
            if not ok:break
            scale=min(1.,640/max(im.shape[:2]))
            im=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            jpg=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,85])[1]
            yield stamp*.001,cv2.cvtColor(cv2.imdecode(jpg,1),cv2.COLOR_BGR2RGB)
    finally: cap.release()

def save(data,dest):
    tmp=dest.with_suffix('.tmp')
    torch.save(data,tmp)
    tmp.replace(dest)

def extract(enc,i,root,rate):
    import itertools
    dest=root/f'real{i}.pt'
    if dest.exists():return
    paths=[p for p in (ROOT/'.cube-local/cv3/live').glob(f'*-{i:02}-spin.webm') if p.with_suffix('.trial.json').exists()]
    assert len(paths)==1
    it=frames(paths[0],rate)
    rows=[];values=[];n=0
    while batch:=list(itertools.islice(it,8)):
        ts,rgb=zip(*batch)
        detected=list(enc.detect(rgb))
        if detected:
            x=np.stack([d[-1] for d in detected])
            values.append(enc.encode(x).cpu().half())
            for k,c,r,q,p in detected:
                rows.append((n+k,ts[k],c,r,q,p))
        n+=len(batch)
    assert len(rows)>0
    data={key:torch.tensor(np.stack(col)) for key,col in zip(('frame','sec','conf','ratio','quad','patch'),zip(*rows))}
    save(dict(**data,tokens=torch.cat(values),n=n,rate=rate),dest)
    print('real',i,n,len(rows),usage(),flush=True)

def synthetic(enc,rank,root):
    dest=root/f'sim{rank}.pt'
    if dest.exists():return
    # Original train0 atlas is disjoint from val, test and the physical groups.
    with np.load(ROOT/'.cube-local/cv3/adapter3/faces.npz') as data:
        x=data['xtrain0'][rank::8]
        y=data['ytrain0'][rank::8]
    rng=np.random.default_rng(92183+rank)
    patches=[];labels=[]
    for p,l in zip(x,y):
        rot=int(rng.integers(4))
        patch=cv2.resize(np.rot90(p,rot),(96,96),interpolation=cv2.INTER_CUBIC).astype('f')
        patch=patch*rng.uniform(.82,1.16)*rng.uniform(.94,1.06,3)
        patches.append(patch.clip(0,255).astype('uint8'))
        labels.append(np.rot90(l.reshape(3,3),rot).flatten())
    tokens=torch.cat([enc.encode(np.stack(patches[i:i+32])).cpu().half() for i in range(0,len(x),32)])
    save(dict(tokens=tokens,labels=torch.tensor(np.stack(labels))),dest)
    print('synthetic',rank,len(x),usage(),flush=True)

if __name__=='__main__':
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument('rank',type=int)
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--rate',type=int,default=14)
    args=ap.parse_args()
    torch.set_num_threads(1);cv2.setNumThreads(1)
    limit(2304)
    print('loading vision backbone',args.rank,flush=True)
    enc=Encoder()
    print('loaded',usage(),flush=True)
    for i in SHARDS[args.rank]:
        extract(enc,i,args.out,args.rate)
        if args.rank<6 and i in TRAIN+VAL:synthetic(enc,args.rank,args.out)
    synthetic(enc,args.rank,args.out)
