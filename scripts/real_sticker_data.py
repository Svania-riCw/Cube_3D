"""Local-only extraction for the first eleven blind captures. No reference during tracking."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import cv2
import numpy as np
from track_cube_video import ROOT, ort
from stream_cube import TARGET, Stream
from fuse_cube_video import calibrated_cells, ORDER

TRAIN=(7,10,11,12,13)
VAL=(14,)
TEST=(15,17)
DIAG=(8,9,16)


def trials(folder):
    result = {}
    for p in sorted(folder.glob('20261229-2*-spin.trial.json')):
        row=json.loads(p.read_text())
        idx=int(row['name'].split('-')[-2])
        if idx not in TRAIN+VAL+TEST+DIAG or idx in result:
            continue
        assert row['blind']
        result[idx]=folder/row['name']
    if set(result)!=set(TRAIN+VAL+TEST+DIAG):
        raise ValueError('Missing captures')
    return result


def extract(item,out,rate):
    i,path=item
    dest=out/f'{i:02}.npz'
    if dest.exists():
        return
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    net=ort.InferenceSession(str(ROOT/'journey/data/pose.onnx'),opt,providers=['CPUExecutionProvider'])
    cam=Stream()
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError('Cannot open capture')
    rows=[];timestamps=[];due=0
    while cap.grab():
        stamp=cap.get(cv2.CAP_PROP_POS_MSEC)
        if stamp<due: continue
        due=max(due+1000/rate,stamp)
        ok,bgr=cap.retrieve()
        if not ok:break
        scale=min(1.,640/max(bgr.shape[:2]))
        small=cv2.resize(bgr,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        jpeg=cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,85])[1]
        rgb=cv2.cvtColor(cv2.imdecode(jpeg,1),cv2.COLOR_BGR2RGB)
        cam.frames+=1
        timestamps.append(stamp/1000)
        best=0.; center=None
        for conf,ratio,q in cam.detect(net,rgb):
            if conf<.17 or ratio<.38: continue
            patch=cv2.warpPerspective(rgb,cv2.getPerspectiveTransform(q,TARGET),(96,96))
            rows.append((cam.frames,conf,ratio,patch))
            cells=calibrated_cells(patch[None])[0]
            purity=cells.max(1)
            if purity[4]<.29 or purity.mean()<.32:continue
            dark=np.clip((90.-patch.max(2))/50,0,1)
            sep=sum(dark[lo:lo+8].mean()+dark[:,lo:lo+8].mean() for lo in (28,60))/4
            quality=float(conf*ratio**.5*purity.mean()**2*(.3+sep))
            if quality>=.045 and quality>best:
                center=q.mean(0)/[rgb.shape[1],rgb.shape[0]]
                best=quality
        if center is not None or cam.frames%2==0:
            cam.center=center
    cap.release()
    frame,conf,ratio,patch=map(np.asarray,zip(*rows))
    with dest.with_suffix('.tmp').open('wb') as f:
        np.savez(f,frame=frame,conf=conf,ratio=ratio,patch=patch,sec=timestamps,rate=rate)
    dest.with_suffix('.tmp').replace(dest)
    print(i,len(timestamps),'frames',len(rows),'faces',round(timestamps[-1],2),'s',flush=True)


def reference(path):
    trial=json.loads(path.with_suffix('.trial.json').read_text())
    if not (trial['blind'] and trial['matches']==54 and trial['replay'] and trial['result']=='correct'):
        raise ValueError('Only fully verified captures can supervise training')
    sol=json.loads(path.with_suffix('.scan.json').read_text())['solution']
    from cube_model import apply_moves,SOLVED_STATE
    assert apply_moves(sol['state'],sol['moves'])==SOLVED_STATE
    labels=np.array([ORDER.index(c) for c in sol['state']]).reshape(6,3,3)
    return labels[:,:,::-1] if sol.get('mirror') else labels


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('live',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--rate',type=int,default=14)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True,exist_ok=True)
    paths=trials(args.live)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda i:extract((i,paths[i]),args.out,args.rate),TRAIN+VAL+TEST+DIAG))
