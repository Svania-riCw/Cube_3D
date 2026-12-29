"""Track the same nine stickers through a three-frame window, estimating visibility."""
from pathlib import Path
import argparse
import os
import json
import time
import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from temporal_cube import Camera,conv,tables
from train_temporal_cube import images


class ViewTrack(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(conv(3,32,5,2),conv(32,48,3,2),conv(48,64),conv(64,64,3,2),
                                   conv(64,80),conv(80,96,3,2),conv(96,96))
        self.coarse=nn.Sequential(conv(96,64,3,2),nn.Flatten(),nn.Linear(64*3*3,192),
                                  nn.LayerNorm(192),nn.SiLU())
        self.geometry=nn.Sequential(nn.Linear(391,256),nn.SiLU(),nn.Linear(256,8))
        self.visibility=nn.Sequential(conv(96,32,1),nn.Flatten(),nn.Linear(32*6*6,128),
                                      nn.SiLU(),nn.Linear(128,63))
        # Relative half-turn ray projections provide a geometric prior.
        # At inference the relative turn comes from the predicted video path.
        poses,_,mid=tables()
        rotation=torch.tensor(mid[0]@poses[0].T,dtype=torch.float32)
        corners=torch.tensor([[-1.,1.,1.],[1.,1.,1.],[1.,-1.,1.],[-1.,-1.,1.]])
        view=corners@rotation.transpose(1,2)
        self.register_buffer('standard',view[...,:2]*torch.tensor([1.,-1.])*6/(6-view[...,2:])/1.96)

    def forward(self,x,relative):
        n=len(x)
        h=self.encoder((x.flatten(0,1).float()/127.5-1).contiguous(memory_format=torch.channels_last))
        code=self.coarse(h).reshape(n,3,-1)
        pair=torch.cat([code,code[:,1:2].expand(-1,3,-1),F.one_hot(relative,7).float()],2)
        vis=self.visibility(h).view(n,3,7,9).float()
        return self.standard[relative]+self.geometry(pair).view(n,3,4,2).float(), vis.gather(2,relative[:,:,None,None].expand(-1,-1,1,9)).squeeze(2)


@torch.no_grad()
def evaluate(net,camera,atlas):
    net.eval()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(9928)
        metrics=[]
        for _ in range(4):
            x,xy,visibility,rel=camera.make(atlas.float(),3,1.,project=True)
            pred,logit=net(x,rel)
            e=(pred-xy).norm(dim=-1).mean(-1)*160
            metrics.append(torch.stack([e[:,1].mean(),e[:,[0,2]].mean(),(e<10).float().mean(),
                                        ((logit>0)==(visibility>.5)).float().mean()]))
    return dict(zip(['center_error_px','adjacent_error_px','under_10px','visibility'],
                    torch.stack(metrics).mean(0).tolist()))


def train(args):
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(.35)
    torch.manual_seed(1501)
    dist.init_process_group('nccl')
    torch.backends.cuda.matmul.allow_tf32=True
    cam=Camera('cuda')
    model=ViewTrack().cuda()
    model.encoder.to(memory_format=torch.channels_last)
    model.visibility[0].to(memory_format=torch.channels_last)
    net=DistributedDataParallel(model,device_ids=[rank],broadcast_buffers=False)
    trainset=images(args.data,'train'+str(rank))
    val=images(args.data,'val')
    opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
    lr=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,total_steps=args.steps,pct_start=.08)
    torch.cuda.manual_seed(4545+rank)
    args.out.mkdir(parents=True,exist_ok=True)
    best=float('inf')
    start=time.time()
    for step in range(1,args.steps+1):
        net.train()
        idx=torch.randint(len(trainset),(args.batch,),device='cuda')
        x,quad,vis,rel=cam.make(trainset[idx].float(),3,min(1.,.3+step/2000),project=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            output,confidence=net(x,rel)
        loss=12*F.smooth_l1_loss(output,quad,beta=.035)+F.binary_cross_entropy_with_logits(confidence,vis)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        if rank==0 and (step<=3 or step%200==0):
            print(step,'loss',round(loss.item(),4),'elapsed',round(time.time()-start,1),flush=True)
        if step in [100,args.steps] or step%400==0:
            if rank==0:
                info=evaluate(model,cam,val)
                print(step,info,flush=True)
                score=info['center_error_px']+info['adjacent_error_px']
                if score<best:
                    best=score
                    torch.save(model.state_dict(),args.out/'temp.pt')
                    (args.out/'temp.pt').replace(args.out/'best.pt')
                    (args.out/'best.json').write_text(json.dumps(dict(step=step,validation=info),indent=2))
            dist.barrier(device_ids=[rank])
    dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--steps',type=int,default=5400)
    p.add_argument('--batch',type=int,default=48)
    train(p.parse_args())
