"""Evaluate unordered unknown-roll recognition on the original held-out states."""
from pathlib import Path
import argparse
import json

import torch
from cube_vlm import Reader, data
from free_spin_views import scramble_views
from cube_vlm_data import ORDER
from cube_model import SOLVED_STATE, apply_moves
from vlm_cube_decode import free_spin


@torch.inference_mode()
def evaluate(args):
    torch.cuda.set_per_process_memory_fraction(.40)
    reader=Reader(args.model,args.adapter,size=args.size,joint=args.joint).cuda().eval()
    x,y=data(args.data,'test')
    images,labels=scramble_views(x,y,925168)
    scores=torch.cat([reader(b.cuda()).cpu() for b in images.split(24)])
    correct=scores.argmax(-1)==labels
    counts=dict(cubes=len(y)//6,stickers=y.numel(),correct_stickers=int(correct.sum()),
                exact_54_unaligned=int(correct.view(-1,54).all(1).sum()),resolved=0,
                verified_on_truth=0,wrong_solution=0,needs_rescan=0)
    for logits,truth in zip(scores.split(6),y.split(6)):
        predicted=free_spin(logits.numpy())
        if not predicted['ok']:
            counts['needs_rescan']+=1
            continue
        counts['resolved']+=1
        gt=''.join(ORDER[i] for i in truth.flatten().tolist())
        if apply_moves(gt,predicted['moves'])==SOLVED_STATE:
            counts['verified_on_truth']+=1
        else:
            counts['wrong_solution']+=1
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/'free_spin.json').write_text(json.dumps(counts,indent=2)+'\n')
    print(json.dumps(counts))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('adapter',type=Path)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--size',type=int,default=192)
    p.add_argument('--joint',action='store_true')
    evaluate(p.parse_args())
