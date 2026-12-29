"""Make compact rectified face training patches. No raw footage leaves intake."""
import argparse
import os
from pathlib import Path
import cv2
import numpy as np
from real_sticker_data import TRAIN,VAL,trials,reference
from fuse_cube_video import calibrated_cells


def down(x):
    return np.stack([cv2.resize(p,(48,48),interpolation=cv2.INTER_AREA) for p in x])


def pack(live,cache,atlas,out):
    paths=trials(live)
    items={}
    for i in TRAIN+VAL:
        truth=reference(paths[i])
        opts=np.unique([np.rot90(f,k).reshape(-1) for f in truth for k in range(4)],axis=0)
        with np.load(cache/f'{i:02}.npz') as d:
            patches=d['patch']
            raw=np.stack([calibrated_cells(p[None])[0] for p in patches])
            raw[:,:,1]=raw[:,:,4]=raw[:,:,1]+raw[:,:,4]
            fit=(raw[:,None]*np.eye(6)[opts]).sum(-1)
            scores=fit.sum(-1)
            idx=scores.argmax(1)
            gap=scores.max(1)-np.partition(scores,-2,axis=1)[:,-2]
            take=(gap>.45)&(scores.max(1)>5.3)&(d['ratio']>.48)&(d['conf']>.21)
            labels=opts[idx[take]].copy()
            labels[fit[np.arange(len(idx)),idx][take]<.45]=6
            items['x'+str(i)]=down(patches[take])
            items['y'+str(i)]=labels.astype('uint8')
            print(i,len(labels),flush=True)
    for split,n in [('train0',384),('val',64)]:
        x=np.load(atlas/(split+'.npy'),mmap_mode='r')[:n].reshape(-1,96,96,3)
        y=np.load(atlas/(split+'-labels.npy'))[:n].reshape(-1,9)
        items['x'+split]=down(x)
        items['y'+split]=y.astype('uint8')
    np.savez_compressed(out,**items)


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    for name in ('live','cache','atlas','out'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    pack(a.live,a.cache,a.atlas,a.out)
