"""Cache frozen, label-free Qwen observations from the first verified camera trials."""
import argparse
import os
from pathlib import Path

import cv2
import torch

from real_sticker_data import TRAIN, VAL, TEST, trials
from replay_spatial_camera import windows, ROOT, ort, SpatialReader


@torch.inference_mode()
def main(args):
    cv2.setNumThreads(1)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    net = ort.InferenceSession(str(ROOT/'journey/data/pose.onnx'),opt,providers=['CPUExecutionProvider'])
    reader = SpatialReader()
    torch.set_num_threads(1)
    print('loaded',flush=True)
    paths = trials(args.live)
    for i in args.groups:
        dest = args.out/f'{i:02}.pt'
        if dest.exists():
            continue
        rows = []
        for frames,evidence in windows(paths[i],net,reader):
            obs,count = reader.encode(frames,evidence)
            if count:
                rows.append({k:v.clone() for k,v in obs.items()})
        assert rows
        torch.save(rows,dest.with_suffix('.tmp'))
        dest.with_suffix('.tmp').replace(dest)
        print(i,len(rows),sum(r['rgb'].size(1) for r in rows),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument('live',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('groups',type=int,nargs='+',choices=TRAIN+VAL+TEST)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    main(args)
