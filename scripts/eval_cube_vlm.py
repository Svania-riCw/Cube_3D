"""Evaluate the frozen adapter on an unseen palette, or solve six rectified photos."""
from pathlib import Path
import argparse
import base64
import json

import cv2
import numpy as np
import torch

from cube_vlm import Reader, data
from cube_vlm_data import ORDER, ROOT
from vlm_cube_decode import predict_and_verify
from cube_model import SOLVED_STATE, apply_moves


def encode(image):
    ok, buf = cv2.imencode('.png', image[:,:,::-1])
    assert ok
    return 'data:image/png;base64,'+base64.b64encode(buf).decode()


def show_state(y):
    return ''.join(ORDER[v] for v in y.flatten().tolist())


@torch.inference_mode()
def evaluate(args):
    torch.cuda.set_per_process_memory_fraction(.4)
    reader = Reader(args.model,args.adapter,size=args.size,joint=args.joint).cuda().eval()
    if args.photos:
        images=[]
        for path in args.photos:
            im=cv2.imread(str(path))
            if im is None:
                raise ValueError('Cannot open '+str(path))
            images.append(cv2.resize(im,(args.size,args.size),interpolation=cv2.INTER_AREA)[:,:,::-1])
        pred=reader(torch.from_numpy(np.stack(images)).cuda()).cpu().numpy()
        print(json.dumps(predict_and_verify(pred),indent=2))
        return
    x,y=data(args.data,'test')
    assert x.shape[1]==args.size
    scores=torch.cat([reader(a.cuda()).cpu() for a in x.split(24)])
    correct=scores.argmax(-1).eq(y)
    metrics=dict(cubes=len(x)//6, faces=len(x), stickers=y.numel(),
                 correct_stickers=correct.sum().item(), correct_faces=correct.all(1).sum().item(),
                 raw_exact=correct.reshape(-1,54).all(1).sum().item(), constrained_exact=0, verified_on_truth=0)
    example=None
    for idx,(logits,gt) in enumerate(zip(scores.split(6),y.split(6))):
        result=predict_and_verify(logits.numpy())
        truth=show_state(gt)
        metrics['constrained_exact']+=int(truth==result['state'])
        succeeded=apply_moves(truth,result['moves'])==SOLVED_STATE
        metrics['verified_on_truth']+=int(succeeded)
        if succeeded and (example is None or (not example['corrected'] and result['corrected'])):
            example=dict(result,index=idx,images=[encode(a.numpy()) for a in x[6*idx:6*idx+6]])
    args.out.mkdir(exist_ok=True,parents=True)
    if example:
        (args.out/'example.json').write_text(json.dumps(example))
    if not args.joint:
        probe=cv2.imread(str(ROOT/'journey/cv/rectified.png'))
        probe=cv2.resize(probe,(args.size,args.size),interpolation=cv2.INTER_AREA)
        one=reader(torch.from_numpy(probe[:,:,::-1].copy()[None]).cuda()).argmax(-1)
        metrics['unlabelled_single_face']=show_state(one)
    (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('adapter',type=Path)
    p.add_argument('--joint',action='store_true')
    p.add_argument('--size',type=int,default=96)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--data',type=Path)
    group.add_argument('--photos',type=Path,nargs=6,metavar='URFDLB')
    p.add_argument('--out',type=Path,default=Path('results/cube-vlm'))
    evaluate(p.parse_args())
