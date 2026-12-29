"""Reacquire independent lighting and viewing conditions without changing the scramble."""
import argparse
import json
import random
from pathlib import Path
import cv2
import numpy as np
import torch

from dense_camera import FaceReader,WEIGHTS,ORDER
from eval_dense_camera import Replay,predict
from stress_dense_camera import render
from cube_vlm_data import sample
from train_neural_color_net import render_synthetic_warped_face


def rescan(seed,attempt,missing=None):
    # Only the renderer gets the hidden colors. The recognizer gets shuffled images.
    _,labels,_=sample(seed,test=True)
    rng=random.Random(seed+117017*attempt)
    nr=np.random.default_rng(seed+309001*attempt)
    frames=[]
    for _ in range(3):
        for f in nr.permutation(6):
            if f==missing:
                continue
            face,_=render_synthetic_warped_face(rng,nr,labels[f].tolist(),palette_idx=4)
            face=cv2.resize(face,(96,96),interpolation=cv2.INTER_AREA)
            frames.append(np.rot90(face[:,:,::-1],int(nr.integers(4))))
    return np.stack(frames)


def attempt(stream,reader,patches):
    stream.patches=patches
    stream.conf=stream.ratio=np.ones(len(patches))
    stream.probs=predict(reader,dict(patch=patches))
    for i in range(len(patches)):
        stream.update([i],np.empty((96,96,3),np.uint8))
        if stream.solution:
            return stream.solution['state']
    return None


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    reader=FaceReader([WEIGHTS.parent/'camera_v4'/f'face{i}.pt' for i in range(3)])
    rows=[]
    if args.retry:
        seeds=[r['seed'] for r in json.loads(args.retry.read_text())['rows'] if r['match'] is None]
    else:
        seeds=range(args.start,args.start+args.count)
    for seed in seeds:
        stream=Replay(reader)
        data,truth=render(seed,6)
        if args.retry:
            answer=attempt(stream,reader,data['patch'])
            assert answer is None, 'First pass differs from recorded run'
        for repeat in range(1,args.rounds+1):
            patches=rescan(seed,repeat,seed%6 if args.missing else None)
            answer=attempt(stream,reader,patches)
            if answer:
                break
        rows.append(dict(seed=seed,match=answer==truth if answer else None,rounds=repeat,frames=stream.frames))
        if len(rows)%20==0 or len(rows)==len(seeds):
            print(len(rows),sum(r['match']==True for r in rows),sum(r['match']==False for r in rows),flush=True)
            args.out.write_text(json.dumps(dict(missing_face=args.missing,retry=bool(args.retry),rows=rows),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--retry',type=Path)
    p.add_argument('--missing',action='store_true')
    p.add_argument('--start',type=int,default=321700000)
    p.add_argument('--count',type=int,default=64)
    p.add_argument('--rounds',type=int,default=3)
    run(p.parse_args())
