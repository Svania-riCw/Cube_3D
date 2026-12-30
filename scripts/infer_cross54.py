"""Offline video -> 54 colours, learned orientation. No trial or reference files."""
import argparse,itertools,json,os,time
from pathlib import Path
import cv2,numpy as np,torch
from cross54_faces import FaceQueries
from spatial_tokens import Encoder,WEIGHTS,frames
from spatial_reobserve import alternatives
from eval_token_memory import heads,select_views,SpatialVotes
from shared_camera_gpu import limit,usage

def load_global():
    d=torch.load(WEIGHTS/'spatial54/cross54/faces.pt',map_location='cpu',weights_only=True)
    net=FaceQueries(d['rounds'],d['triples'])
    net.load_state_dict(d['weights'])
    return net.eval()

@torch.inference_mode()
def infer(path,enc,models,net,mode='mean'):
    start=time.monotonic()
    memory=SpatialVotes(models,mode,solve=False)
    previous=None
    last=first=None
    seen=None
    it=frames(path,14)
    total=0
    while batch:=list(itertools.islice(it,8)):
        ts,rgb=zip(*batch)
        total+=len(batch)
        rows=list(enc.detect(rgb))+list(alternatives(enc,rgb))
        if not rows:continue
        data=dict(frame=torch.tensor([s[0] for s in rows]),
                  conf=torch.tensor([s[1] for s in rows]),ratio=torch.tensor([s[2] for s in rows]),
                  tokens=enc.encode(np.stack([s[4] for s in rows])).cpu().half())
        for j,encoded in select_views(models,data):
            k,conf,ratio,_,_=rows[j]
            memory.push(encoded,conf,ratio)
            if min(memory.counts)==0 or np.array_equal(memory.board,seen):continue
            seen=memory.board.copy()
            p,u,_,_=net(torch.from_numpy(seen)[None])
            confidence,color=p[0].max(-1)
            code=''.join('URFDLB'[int(c)] for c in color)
            last=dict(state=code,sec=round(ts[k],3),low=float(confidence.min()),roll=u[0].argmax(-1).tolist())
            ok=last['low']>=.60
            if ok and previous==code and first is None:first=last
            previous=code if ok else None
    return dict(first=first,last=last,frames=total,counts=memory.counts,compute_sec=round(time.monotonic()-start,3))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('video',type=Path,nargs='+')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['mean','learned'],default='mean')
    p.add_argument('--shard',action='store_true',help='Use LOCAL_RANK out of WORLD_SIZE sorted clips')
    args=p.parse_args()
    rank=int(os.getenv('LOCAL_RANK','0'))
    torch.cuda.set_device(rank)
    torch.set_num_threads(1);cv2.setNumThreads(1)
    limit(5000)
    enc=Encoder()
    models,_=heads(WEIGHTS/'spatial54/token_memory')
    net=load_global()
    paths=args.video
    if args.shard:
        paths=sorted(paths,key=lambda f:-f.stat().st_size)[rank::int(os.getenv('WORLD_SIZE','4'))]
    args.out.mkdir(exist_ok=True,parents=True)
    for f in paths:
        result=infer(f,enc,models,net,args.mode)
        dst=args.out/(f.stem+'.json')
        dst.write_text(json.dumps(result,indent=2))
        print(f.name[-12:],result['frames'],result['compute_sec'],result['counts'],flush=True)
    print('DONE',usage())
