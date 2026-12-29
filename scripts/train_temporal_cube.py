"""Train a recurrent rigid-pose model with a fresh camera path at every update."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from temporal_cube import VideoPose, Camera, smooth_path


def images(folder,split,part=None):
    raw=np.load(folder/(split+'.npy'),mmap_mode='r')
    if part is not None:
        raw=raw[part::2]
    x=torch.from_numpy(np.array(raw)).to('cuda')
    return x.permute(0,4,1,2,3).reshape(len(x),3,-1,x.size(3))


@torch.no_grad()
def evaluate(net,cam,val,steps=4):
    net.eval()
    counts=[]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(937122)
        for i in range(steps):
            video,p,a=cam.make(val[i%4*16:(i%4+1)*16].float(),9,.9)
            pi,ai,_=net(video)
            pred,move=smooth_path(pi,ai,cam.trans)
            ok=pred.eq(p)
            counts.append(torch.stack([ok.float().mean(),move.eq(a).float().mean(),
                                       ok.all(1).float().mean(),pi.argmax(-1).eq(p).float().mean()]))
    return dict(zip(['pose','action','full_path','raw_pose'],torch.stack(counts).mean(0).tolist()))


def run(args):
    rank=int(os.environ['LOCAL_RANK'])
    world=int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(.39)
    torch.manual_seed(4907)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    dist.init_process_group('nccl')
    cam=Camera('cuda')
    model=VideoPose().cuda()
    model.cnn.to(memory_format=torch.channels_last)
    if args.initial:
        model.load_state_dict(torch.load(args.initial,map_location='cpu',weights_only=True))
    net=DistributedDataParallel(model,device_ids=[rank],broadcast_buffers=False)
    train=images(args.data,'train'+str(rank%4),rank//4 if world==8 else None)
    val=images(args.data,'val')
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,fused=True,weight_decay=.01)
    lr=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=args.lr,total_steps=args.steps,pct_start=.08)
    torch.cuda.manual_seed(7805+rank)
    args.out.mkdir(parents=True,exist_ok=True)
    best=-1.
    start=time.time()
    if rank==0:
        print('world',world,'batch',args.batch*world,'shard',train.shape,'parameters',sum(p.numel() for p in model.parameters()))
    for step in range(1,args.steps+1):
        net.train()
        ids=torch.randint(len(train),(args.batch,),device='cuda')
        video,p,a=cam.make(train[ids].float(),args.length,min(1.,.4+1.3*step/args.steps))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pi,ai,ci=net(video)
        def ce(x,t):return F.cross_entropy(x.flatten(0,1),t.flatten())
        loss=ce(pi,p)+ce(ai,a)+.6*ce(ci,cam.front[p])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        if rank==0 and (step<=3 or step%100==0):
            print(time.ctime(),step,'loss',round(loss.item(),4),'elapsed',round(time.time()-start,1),
                  'peak GB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
        if step in (50,200,args.steps) or step%400==0:
            if rank==0:
                metrics=evaluate(model,cam,val,8)
                record=dict(step=step,time=time.ctime(),clips=step*args.batch*world,validation=metrics)
                print(json.dumps(record),flush=True)
                with (args.out/'history.jsonl').open('a') as f:
                    print(json.dumps(record),file=f)
                score=metrics['pose']+metrics['action']+.25*metrics['full_path']
                if score>best:
                    best=score
                    torch.save(model.state_dict(),args.out/'next.pt')
                    (args.out/'next.pt').replace(args.out/'best.pt')
                    (args.out/'best.json').write_text(json.dumps(record,indent=2)+'\n')
                torch.save(dict(step=step,net=model.state_dict(),opt=opt.state_dict(),lr=lr.state_dict()),args.out/'latest.pt')
            dist.barrier(device_ids=[rank])
    dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--steps',type=int,default=4800)
    p.add_argument('--initial',type=Path)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--length',type=int,default=7)
    p.add_argument('--batch',type=int,default=20)
    run(p.parse_args())
