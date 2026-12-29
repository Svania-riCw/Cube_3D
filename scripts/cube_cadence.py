"""Extract stable keyframes and intermediate views at unknown turning speed."""
from pathlib import Path
import argparse
import time
import json
import cv2
import numpy as np
from scipy.signal import find_peaks
import torch
from torch import nn,distributed as dist
from torch.nn.parallel import DistributedDataParallel
from temporal_cube import Camera,conv


class Cadence(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=nn.Sequential(conv(3,24,5,2),conv(24,40,3,2),conv(40,48),conv(48,64,3,2),
                                 conv(64,72),conv(72,96,3,2),conv(96,128,3,2),
                                 nn.Flatten(),nn.Linear(128*3*3,128),nn.SiLU(),nn.Linear(128,1))

    def forward(self,x):
        return self.model((x.float()/127.5-1).contiguous(memory_format=torch.channels_last)).float().squeeze(-1)


@torch.no_grad()
def retime(net,frames,extras=0):
    tiny=np.stack([cv2.resize(f,(96,96),interpolation=cv2.INTER_AREA) for f in frames])
    x=torch.from_numpy(tiny).permute(0,3,1,2).to(next(net.parameters()).device)
    score=torch.cat([net(chunk) for chunk in x.split(128)]).cpu().numpy()
    return select_frames(score,extras)


def select_frames(score, extras=0):
    peaks=find_peaks(np.r_[-1.6,score,-1.6],height=-.05,prominence=.68,distance=3)[0]-1
    if len(peaks)<2:
        return ([],[]) if extras else []
    selected=[int(peaks[0])]
    for a,b in zip(peaks[:-1],peaks[1:]):
        # Nearest sampled midpoint in angular space, even during a slow pause.
        valley=score[a+1:b]
        at=int(valley.argmin()+a+1)
        if score[at]<-.32:
            selected.extend([at,int(b)])
        elif score[b]>score[selected[-1]]:
            selected[-1]=int(b)
    if not extras:
        return selected
    # Collect distinct alternative views between the two surrounding valleys.
    # A new frame can reveal cells that a finger hid at the selected maximum.
    views=[]
    for i in range(0,len(selected),2):
        left=selected[i-1]+1 if i else 0
        right=selected[i+1] if i+1<len(selected) else len(score)
        candidates=[j for j in range(left,right) if j!=selected[i] and score[j]>.22]
        views.append(sorted(candidates,key=lambda j:-score[j])[:extras])
    return selected,views


def train(args):
    import os
    from train_temporal_cube import images
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(.24)
    dist.init_process_group('nccl')
    torch.manual_seed(88)
    cam=Camera('cuda')
    model=Cadence().cuda()
    model.model[:7].to(memory_format=torch.channels_last)
    net=DistributedDataParallel(model,device_ids=[rank],broadcast_buffers=False)
    data=images(args.folder,'train'+str(rank%4),rank//4)
    val=images(args.folder,'val')
    opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
    lr=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,total_steps=args.steps,pct_start=.08)
    args.out.mkdir(exist_ok=True,parents=True)
    torch.cuda.manual_seed(951+rank)
    best=1e9
    start=time.time()
    for step in range(1,args.steps+1):
        net.train()
        idx=torch.randint(len(data),(96,),device='cuda')
        pixels,y=cam.make(data[idx].float(),1,.9,phase=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=net(pixels)
        loss=(pred-y).square().mean()
        loss.backward()
        opt.step()
        lr.step()
        if step%200==0 or step in (1,50,args.steps):
            if rank==0:
                model.eval()
                errors=[]
                with torch.random.fork_rng(devices=[rank]),torch.no_grad():
                    torch.cuda.manual_seed(123)
                    for _ in range(12):
                        x,v=cam.make(val.float(),1,1.,phase=True)
                        errors.append((model(x)-v).abs().mean())
                mae=torch.stack(errors).mean().item()
                print(step,'MAE',mae,'seconds',time.time()-start,flush=True)
                if mae<best:
                    best=mae
                    torch.save(model.state_dict(),args.out/'best.pt')
                    (args.out/'best.json').write_text(json.dumps(dict(step=step,mae=mae)))
            dist.barrier(device_ids=[rank])
    dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--steps',type=int,default=2400)
    train(p.parse_args())
