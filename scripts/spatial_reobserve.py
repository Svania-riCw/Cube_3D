"""Additional Qwen detections under camera transforms, preserving actual frame IDs."""
import argparse
import itertools
import os
import cv2
import numpy as np
import torch
from spatial_tokens import Encoder, ROOT, OUT, frames, save, TARGET, limit, usage, VAL, TEST

def alternatives(enc,rgb):
    for flip in (True,False):
        images=[];offset=[]
        for im in rgb:
            h,w=im.shape[:2]
            edge=min(h,w)
            x,y=(w-edge)//2,(h-edge)//2
            images.append(im[:,::-1] if flip else im[y:y+edge,x:x+edge])
            offset.append(np.float32([x,y]))
        for k,c,r,q,_ in enc.detect(images):
            if flip:
                q[:,0]=rgb[k].shape[1]-1-q[:,0]
                q=q[[1,0,3,2]]
            else:q=q+offset[k]
            p=cv2.warpPerspective(rgb[k],cv2.getPerspectiveTransform(q,TARGET),(96,96))
            yield k,c,r,q,p

def run(enc,i):
    dest=OUT/f'alt{i}.pt'
    if dest.exists():return
    path,=(ROOT/'.cube-local/cv3/live').glob(f'*-{i:02}-spin.webm')
    it=frames(path,14)
    rows=[];tokens=[];n=0
    while batch:=list(itertools.islice(it,8)):
        ts,rgb=zip(*batch)
        detected=list(alternatives(enc,rgb))
        if detected:
            tokens.append(enc.encode(np.stack([d[-1] for d in detected])).cpu().half())
            rows.extend((n+k,ts[k],c,r) for k,c,r,q,p in detected)
        n+=len(batch)
    data={key:torch.tensor(np.stack(col)) for key,col in zip(('frame','sec','conf','ratio'),zip(*rows))}
    save(dict(**data,tokens=torch.cat(tokens),n=n,rate=14),dest)
    print(i,n,len(rows),usage(),flush=True)

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('groups',type=int,nargs='+',choices=VAL+TEST)
    args=p.parse_args()
    torch.set_num_threads(1);cv2.setNumThreads(1)
    limit(2304)
    encoder=Encoder()
    for i in args.groups:run(encoder,i)
