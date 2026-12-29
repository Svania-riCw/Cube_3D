"""Fresh physical scrambles, independent face rolls, occluded revisits, no face IDs at inference."""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2
import torch

from cube_vlm_data import sample
from dense_camera import FaceReader,WEIGHTS,ORDER
from eval_dense_camera import predict,scan


def render(seed,visits):
    images,y,_=sample(seed,test=True)
    rng=np.random.default_rng(seed+215)
    frames=[]
    for _ in range(visits):
        for i in rng.permutation(6):
            patch=np.rot90(images[i],int(rng.integers(4)))
            src=np.float32([[0,0],[95,0],[95,95],[0,95]])
            dst=src+rng.uniform(-6,6,(4,2)).astype('f')
            out=cv2.warpPerspective(patch,cv2.getPerspectiveTransform(src,dst),(96,96))
            if rng.random()<.45:
                center=tuple(map(int,rng.integers(0,96,2)))
                cv2.circle(out,center,int(rng.integers(9,21)),(189,126,95),-1)
            out=out.astype('f')*rng.uniform(.81,1.17)*rng.uniform(.95,1.05,3)
            frames.append(np.clip(out,0,255).astype(np.uint8))
    n=len(frames)
    return dict(patch=np.stack(frames),conf=np.ones(n),ratio=np.ones(n),frame=np.arange(1,n+1),sec=np.arange(n)/14),''.join(ORDER[j] for j in y.flat)


def run(args):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    reader=FaceReader(args.weights)
    rows=[]
    for seed in range(args.start,args.start+args.count):
        data,truth=render(seed,args.visits)
        data['probs']=predict(reader,data)
        state,stats=scan(data,1,0)
        rows.append(dict(seed=seed,match=state==truth if state else None,frames=stats['frames']))
        if len(rows)%20==0 or len(rows)==args.count:
            print(len(rows),sum(r['match']==True for r in rows),sum(r['match']==False for r in rows),flush=True)
            args.out.write_text(json.dumps(dict(visits=args.visits,rows=rows),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--start',type=int,required=True)
    parser.add_argument('--count',type=int,default=64)
    parser.add_argument('--visits',type=int,default=6)
    parser.add_argument('--weights',type=Path,nargs='+',default=[WEIGHTS/'standard.pt',WEIGHTS/'strong.pt'])
    run(parser.parse_args())
