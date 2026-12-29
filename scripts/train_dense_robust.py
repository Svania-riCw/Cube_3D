"""Fine tune with a wider simulated palette, additional lighting conditions and exposure clipping."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from dense_face_net import FaceNet,distort
from shared_camera_gpu import limit, usage


@torch.no_grad()
def vary_color(x,amount):
    n=len(x)
    def r(channels=1):
        return torch.rand(n,channels,1,1,device=x.device)
    # Vary saturation, brightness and contrast coherently over a whole face.
    # Preserve achromatic stickers under a neutral light.
    gray=x.mean(1,keepdim=True)
    x=x+(gray-x)*((r()*1.2-.2)*amount)
    x=x*(1+amount*(r(3)-.5)*.48)
    return (x+(r()-.36)*amount*.35).clamp(0,1)


def main(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    limit(1536)
    args.out.mkdir(exist_ok=True,parents=True)
    with np.load(args.data) as d:
        def get(ids):
            x,y=[np.concatenate([d[key+str(i)] for i in ids]) for key in ['x','y']]
            return torch.tensor(x,device='cuda').permute(0,3,1,2),torch.tensor(y,device='cuda').long()
        real=get([7,10,11,12,13])
        val=get([14])
        synval=get(['val'])
    rgb=np.load(args.atlas/f'train{args.shard}.npy',mmap_mode='r')
    labels=np.load(args.atlas/f'train{args.shard}-labels.npy',mmap_mode='r').reshape(-1,9)
    buf=[]
    for i in range(0,len(rgb),128):
        t=torch.tensor(rgb[i:i+128],device='cuda').reshape(-1,96,96,3).permute(0,3,1,2)
        buf.append(F.avg_pool2d(t.float(),2).round().byte())
    sim=torch.cat(buf),torch.tensor(labels,device='cuda').long()
    del buf
    print('simulation',len(labels),'training faces',flush=True)
    model=FaceNet().cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(args.start,weights_only=True,map_location='cpu'))
    opt=torch.optim.AdamW(model.parameters(),lr=.0006)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0012,total_steps=args.steps,pct_start=.08)
    def batch(pair,n):
        ids=torch.randint(len(pair[0]),(n,),device='cuda')
        return pair[0][ids].float()/255.,pair[1][ids]
    @torch.no_grad()
    def check(pair):
        x,y=pair
        logits=model(x.float()/255.)
        return dict(errors=int(((logits.argmax(-1)!=y)&(y<6)).sum()),loss=float(F.cross_entropy(logits.flatten(0,1),y.flatten())))
    start=time.monotonic()
    best=1e9
    for step in range(1,args.steps+1):
        model.train()
        xr,yr=batch(real,32)
        xs,ys=batch(sim,80)
        x=torch.cat([xr,vary_color(xs,args.color)])
        x,y=distort(x,torch.cat([yr,ys]),1.)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(x)
            loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),label_smoothing=.006)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step%400==0 or step==args.steps:
            model.eval()
            scores=[check(data) for data in (val,synval)]
            print(step,scores,round(time.monotonic()-start,1),flush=True)
            metric=sum(r['loss'] for r in scores)
            if metric<best:
                best=metric
                selected=dict(step=step,real=scores[0],synthetic=scores[1])
                torch.save({k:v.cpu() for k,v in model.state_dict().items()},args.out/'face.pt')
    report=dict(steps=args.steps,shard=args.shard,seed=args.seed,color=args.color,selected=selected,gpu=usage())
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('atlas','data','start','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--seed',type=int,default=72117)
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--color',type=float,default=.25)
    p.add_argument('--shard',type=int,required=True)
    main(p.parse_args())
