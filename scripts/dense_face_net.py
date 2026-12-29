"""Color and occlusion prediction on a rectified face, with online viewpoint augmentation."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class FaceNet(nn.Module):
    def __init__(self):
        super().__init__()
        def block(a,b,s=2):
            return nn.Sequential(nn.Conv2d(a,b,3,s,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())
        self.net=nn.Sequential(block(3,24),block(24,32),block(32,48),block(48,64),nn.Conv2d(64,7,1))

    def forward(self,x):
        y=self.net((x-.5)*2)
        return y.permute(0,2,3,1).reshape(-1,9,7)


@torch.no_grad()
def distort(x,y,strength=1.):
    n=len(x)
    device=x.device
    def rnd(): return torch.rand(n,1,1,device=device)
    def noise(): return rnd()*2-1
    roll=torch.randint(4,(n,),device=device)
    turns=torch.stack([torch.rot90(torch.arange(9,device=device).reshape(3,3),k).flatten() for k in range(4)])
    y=y.gather(1,turns[roll])
    # Inverse projective warp with small residual corner errors after detection.
    angle=roll[:,None,None]*1.57079632679+.085*strength*noise()
    u=torch.linspace(-1,1,x.size(2),device=device)
    v,h=torch.meshgrid(u,u,indexing='ij')
    z=1+.045*strength*(h*noise()+v*noise())
    a=(h*(1+.075*strength*noise())+.065*strength*noise())/z
    b=(v*(1+.075*strength*noise())+.065*strength*noise())/z
    c,s=angle.cos(),angle.sin()
    grid=torch.stack((a*c-b*s,a*s+b*c),-1)
    out=F.grid_sample(x,grid,align_corners=True)
    brightness=1+.21*strength*noise()
    color=(torch.rand(n,3,1,1,device=device)-.5)*.12*strength
    out=out*(brightness[:,None]+color)+.018*strength*torch.randn_like(out)
    # Fingertips entering from an arbitrary edge. Teach abstention on blocked cells.
    direction=rnd()*6.283185
    cx=direction.cos()*(.64+rnd()*.63)
    cy=direction.sin()*(.64+rnd()*.63)
    mask=((h-cx)**2+(v-cy)**2<((.18+.33*rnd())*strength)**2)&(rnd()<.52)
    skin=out.new_tensor([.82,.59,.45])[None,:,None,None]*(.6+.57*rnd()[:,None])
    out=torch.where(mask[:,None],skin,out)
    frac=F.avg_pool2d(mask.float()[:,None],16,16).reshape(n,9)
    y=y.masked_fill(frac>.4,6)
    return out.clamp(0,1),y


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    free,total=torch.cuda.mem_get_info()
    if free<2560*2**20:
        raise RuntimeError('Low free memory')
    torch.cuda.set_per_process_memory_fraction(1536*2**20/total)
    print(torch.cuda.get_device_name(), 'starting free MiB',free//2**20,flush=True)
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    train_ids=[i for i in [7,10,11,12,13,14] if i!=args.fold]
    with np.load(args.data) as data:
        def load(ids):
            x,y=[torch.tensor(np.concatenate([data[key+str(i)] for i in ids]),device='cuda') for key in ('x','y')]
            return x.permute(0,3,1,2).float()/255.,y.long()
        real=load(train_ids)
        sim=load(['train0'])
        val=load([args.fold])
        synth=distort(*load(['val']))
    model=FaceNet().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.003,args.steps,pct_start=.08)
    def batch(pair,n):
        ids=torch.randint(len(pair[0]),(n,),device='cuda')
        return tuple(v[ids] for v in pair)
    @torch.no_grad()
    def metrics(pair):
        x,y=pair
        logits=model(x)
        pred=logits.argmax(-1)
        errors=(pred!=y)&(y!=6)
        return dict(visible=int((y!=6).sum()),wrong=int(errors.sum()),occluded=int((y==6).sum()),
                    rejected=int(((pred==6)&(y==6)).sum()),loss=float(F.cross_entropy(logits.flatten(0,1),y.flatten())))
    start=time.monotonic()
    for step in range(1,args.steps+1):
        model.train()
        x,y=[torch.cat(p) for p in zip(batch(real,48),batch(sim,48))]
        x,y=distort(x,y,args.strength)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model(x)
            loss=F.cross_entropy(pred.flatten(0,1),y.flatten(),label_smoothing=.015)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step%300==0 or step==args.steps:
            print(step,round(float(loss),4),round(time.monotonic()-start,1),flush=True)
    model.eval()
    report=dict(train=train_ids,fold=args.fold,steps=args.steps,strength=args.strength,seed=args.seed,
                device=torch.cuda.get_device_name(),real=metrics(val),sim=metrics(synth),
                peak_mib=round(torch.cuda.max_memory_allocated()/2**20,2),
                reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,2))
    print(report,flush=True)
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},out/'face.pt')
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('data',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--seed',type=int,default=9831)
    ap.add_argument('--fold',type=int,default=14,choices=[7,10,11,12,13,14])
    ap.add_argument('--steps',type=int,default=1500)
    ap.add_argument('--strength',type=float,default=1.)
    train(ap.parse_args())
