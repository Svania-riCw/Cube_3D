"""Run the frozen temporal reader on a local video. Do not save RGB frames."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from scan_video_cube import Scanner,scan_clip,trained
from cube_cadence import Cadence
from temporal_reconstruction import reconstruct

ROOT=Path(__file__).resolve().parents[1]


def read_frames(video,rate,roi,mirror):
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError('Cannot open video')
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps<=0:
            raise ValueError('Cannot determine frame rate')
        step=max(1.,fps/rate)
        frames=[]
        positions=[]
        i=0
        while cap.grab():
            if i>=round(len(frames)*step):
                ok,im=cap.retrieve()
                if not ok:
                    raise ValueError(f'Cannot decode frame {i}')
                h,w=im.shape[:2]
                side=min(w,h)
                x,y,s=roi or ((w-side)//2,(h-side)//2,side)
                if min(x,y)<0 or s<=0 or x+s>w or y+s>h:
                    raise ValueError('The crop must fit inside every frame')
                patch=im[y:y+s,x:x+s]
                if mirror:
                    patch=cv2.flip(patch,1)
                rgb=cv2.cvtColor(cv2.resize(patch,(320,320),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                frames.append(rgb)
                positions.append(i)
                if len(frames)>1200:
                    raise ValueError('Use a shorter clip or a lower sample rate')
            i+=1
        if len(frames)<3:
            raise ValueError('Too few frames')
        return frames,np.array(positions),fps
    finally:
        cap.release()


def main(args):
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.32)
    raw,positions,fps=read_frames(args.video,args.rate,args.crop,args.mirror)
    weights=args.models/'temporal'
    scanner=Scanner(args.base,args.models,weights/'pose.pt',weights/'tracker.pt')
    timing=trained(Cadence(),weights/'cadence.pt')
    obs=scan_clip(scanner,timing,raw)
    result=reconstruct(obs) if 'scores' in obs else dict(ok=False,reason='no_views')
    # A consistent prediction has not yet been verified against a physical cube.
    report=dict(source_fps=fps,sampled_frames=len(raw),
                keyframes=positions[obs['indices'][::2]].tolist(),
                result=result,verified_on_original=None)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(len(raw),'frames,',len(report['keyframes']),'keyframes,',result.get('reason','candidate'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--base',type=Path,default=ROOT/'.cube-local/cv3/qwen')
    p.add_argument('--models',type=Path,default=ROOT/'models/cube_vlm')
    p.add_argument('--rate',type=float,default=12.)
    p.add_argument('--crop',nargs=3,type=int,metavar=('X','Y','SIDE'))
    p.add_argument('--mirror',action='store_true',help='Undo a mirrored camera recording')
    args=p.parse_args()
    if not 0<args.rate<=120:
        p.error('Expected 0 < rate <= 120')
    if args.video.resolve()==args.out.resolve():
        p.error('Choose a separate output file')
    main(args)
