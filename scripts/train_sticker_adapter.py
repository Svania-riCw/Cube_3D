"""Adapt the simulation-trained 5x5 sticker reader using verified physical states."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from real_sticker_data import TRAIN,VAL,TEST,trials,reference
from fuse_cube_video import calibrated_cells
from train_spatial_memory import CubeMemory


def samples(patches):
    cells=patches.reshape(-1,3,32,3,32,3).transpose(0,1,3,2,4,5).reshape(-1,9,32,32,3)
    return cells[:,:,6:27:5,6:27:5].reshape(-1,9,25,3)


def align(data,truth):
    # Treat red and orange as the same color during pose selection. Only the
    # known scramble distinguishes them when assigning the supervision.
    patches=data['patch']
    cells=np.stack([calibrated_cells(p[None])[0] for p in patches])
    options=np.stack([np.rot90(f,k).reshape(-1) for f in truth for k in range(4)])
    options=np.unique(options,axis=0)
    coarse=cells.copy()
    coarse[:,:,1]=coarse[:,:,4]=cells[:,:,1]+cells[:,:,4]
    fit=(coarse[:,None]*np.eye(6)[options]).sum(-1)
    scores=fit.sum(-1)
    winner=scores.argmax(1)
    gap=scores.max(1)-np.partition(scores,-2,axis=1)[:,-2]
    take=(gap>.45)&(scores.max(1)>5.3)&(data['ratio']>.48)&(data['conf']>.21)
    labels=options[winner[take]]
    visible=fit[np.arange(len(winner)),winner][take]>.45
    return samples(patches[take])[visible],labels[visible],int(take.sum())


def data_for(args,ids):
    paths=trials(args.live)
    rows=[]
    for idx in ids:
        with np.load(args.cache/f'{idx:02}.npz') as data:
            x,y,n=align(data,reference(paths[idx]))
            print('group',idx,'aligned faces',n,'stickers',len(y),'colors',np.bincount(y,minlength=6),flush=True)
            rows.append((x,y))
    return tuple(torch.tensor(np.concatenate(v),device=args.device) for v in zip(*rows))


class Readout(nn.Module):
    def __init__(self,weights):
        super().__init__()
        memory=CubeMemory(structured=True)
        memory.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        self.patch=memory.patch
        self.read_color=memory.read_color

    def forward(self,x):
        features=torch.cat([x.flatten(1),x.mean(1),x.std(1)],1)
        return self.read_color(self.patch(features))


@torch.no_grad()
def metrics(net,data):
    x,y=data
    out=net(x.float()/255.)
    pred=out.argmax(1)
    hot=(y==1)|(y==4)
    errors=(pred!=y)
    return dict(n=len(y),wrong=int(errors.sum()),red_orange=int(hot.sum()),red_orange_wrong=int((hot&errors).sum()),
                red_as_orange=int(((y==1)&(pred==4)).sum()),orange_as_red=int(((y==4)&(pred==1)).sum()),
                loss=round(F.cross_entropy(out,y).item(),6))


def run(args):
    os.umask(0o077)
    args.out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(9703)
    torch.set_num_threads(1)
    device=args.device
    print('device',device,torch.cuda.get_device_name() if device=='cuda' else '',flush=True)
    x,y=data_for(args,TRAIN)
    val=data_for(args,VAL)
    model=Readout(args.weights).to(device)
    baseline=metrics(model,val)
    print('initial validation',baseline,flush=True)
    opt=torch.optim.AdamW([{'params':model.patch.parameters(),'lr':.0003},
                          {'params':model.read_color.parameters(),'lr':.001}],weight_decay=.002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps)
    # Replay clean synthetic stickers to retain colors outside this camera's palette.
    atlas=np.load(args.atlas/'train0.npy',mmap_mode='r')[:384]
    sy=torch.tensor(np.load(args.atlas/'train0-labels.npy')[:384].flatten(),device=device).long()
    sx=torch.tensor(samples(atlas).reshape(-1,25,3),device=device)
    pool=[torch.where(y==c)[0] for c in range(6)]
    assert all(len(idx)>0 for idx in pool)
    best=(baseline['wrong'],baseline['loss'])
    selected=dict(step=0,validation=baseline)
    torch.save(model.state_dict(),args.out/'reader.pt')
    start=time.monotonic()
    for step in range(1,args.steps+1):
        ids=torch.cat([p[torch.randint(len(p),(64,),device=device)] for p in pool])
        back=torch.randint(len(sx),(128,),device=device)
        rgb=torch.cat([x[ids],sx[back]]).float()/255
        target=torch.cat([y[ids],sy[back]])
        def rnd(c):return torch.randn(len(rgb),1,c,device=device)
        rgb=(rgb*(1+.085*rnd(1)+.025*rnd(3))+.012*rnd(3)+.015*torch.randn_like(rgb)).clamp(0,1)
        loss=F.cross_entropy(model(rgb),target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step%100==0 or step in (20,50,args.steps):
            result=metrics(model,val)
            print(step,round(loss.item(),5),result,round(time.monotonic()-start,2),flush=True)
            if (result['wrong'],result['loss'])<best:
                best=result['wrong'],result['loss']
                selected=dict(step=step,validation=result)
                torch.save(model.state_dict(),args.out/'reader.pt')
    model.load_state_dict(torch.load(args.out/'reader.pt',map_location=device,weights_only=True))
    test=data_for(args,TEST)
    report=dict(train=list(TRAIN),val=list(VAL),test=list(TEST),device=device,steps=args.steps,train_stickers=len(y),
                validation_before=baseline,selected=selected,test_before=metrics(Readout(args.weights).to(device),test),
                test_after=metrics(model,test),parameters=sum(p.numel() for p in model.parameters()))
    print(report,flush=True)
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez(args.out/'reader.npz', **{k:v.cpu().numpy() for k,v in model.state_dict().items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ('live','cache','atlas','out'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--steps',type=int,default=900)
    parser.add_argument('--weights',type=Path,default=Path('models/cube_vlm/spatial54/structured.pt'))
    run(parser.parse_args())
