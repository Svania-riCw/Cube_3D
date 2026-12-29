"""Jointly supervise overlapping Qwen views and the 24 x 7 x 7 legal trajectories."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from train_spatial_vlm import Motion, SpatialReader, restore_heads, save, load, loss, stats


def render(task, x, bank_id, strength):
    n, device = len(x), x.device
    def rand(*size):
        return torch.rand(n, *size, device=device)
    p = torch.randint(24, (n,), device=device)
    a, b = torch.randint(7, (2,n), device=device)
    q = task.turns[p,a]
    r = task.turns[q,b]
    poses = torch.stack([p,q,r],1)
    atlas = x.permute(0,4,1,2,3).reshape(n,3,-1,96).float()
    bank = task.banks[bank_id]
    count = len(bank)//24
    grid = bank[poses*count + torch.randint(count,(n,3),device=device)]
    grid = grid.flatten(1,2)
    rgb = F.grid_sample(atlas,grid,align_corners=False)
    bg = F.interpolate(rand(3,6,4)*135+12,size=rgb.shape[-2:],mode='bilinear')
    rgb = torch.where(grid[:,None,:,:,0]>1.1,bg,rgb).view(n,3,3,128,128).transpose(1,2)
    # White balance and gain are correlated within a clip. Fingers persist and drift.
    gain = .58 + .61*rand(1,1,1,1)
    rgb = rgb * (1+strength*(gain*(.80+.40*rand(1,3,1,1))-1)) + rand(3,1,1,1)*8
    line = torch.linspace(-1,1,128,device=device)
    u,v = line[None,None,None,None,:],line[None,None,None,:,None]
    side = torch.where(rand(1,1,1,1)>.5,-1.,1.)
    drift = torch.arange(3,device=device)[None,:,None,None,None]*(rand(1,1,1,1)-.5)*.27
    d = ((u*side+.75-.63*rand(1,1,1,1)-drift).clamp_min(0)**2 +
         (v-.25*u+.8-1.6*rand(1,1,1,1))**2)
    mask = ((.006+.026*rand(1,1,1,1)-d)*380).clamp(0,1)*(rand(1,1,1,1)<.72*strength)
    rgb = torch.lerp(rgb,rgb.new_tensor([211,145,112])[None,None,:,None,None]*(.6+.5*rand(1,1,1,1)),mask)
    blurred = F.avg_pool2d(rgb.flatten(0,1),(1,7),1,(0,3)).view_as(rgb)
    rgb = torch.where(rand(3,1,1,1)<.25*strength,blurred,rgb)
    frames = rgb.clamp(0,255).byte().permute(0,1,3,4,2)
    pairs = torch.cat([frames[:,:2],frames[:,1:]],3).flatten(0,1)
    target = torch.stack([p,q,a,q,r,b],1).reshape(-1,3)
    return pairs, target


def trajectory(out, turns):
    first, middle, action = [z.reshape(-1,2,z.shape[-1]) for z in out]
    p, q, r = first[:,0], (first[:,1]+middle[:,0])*.5, middle[:,1]
    return (p[:,:,None,None] + q[:,turns][:,:,:,None] + r[:,turns[turns]] +
            .5*(action[:,0,None,:,None]+action[:,1,None,None,:])).flatten(1)


@torch.no_grad()
def evaluate(model, task, bank, data, repeats, rank, world, batch):
    model.eval()
    totals = torch.zeros(7,device='cuda')
    x,y=data
    task.eval_bank=bank
    with torch.random.fork_rng(devices=[rank]):
        torch.cuda.manual_seed(9813+rank)
        for _ in range(repeats):
            for ids in torch.arange(rank,len(x),world,device='cuda').split(batch):
                pairs,labels=render(task,x[ids],bank,1.)
                out=model(pairs)
                ids3=trajectory(out,task.turns).argmax(1)
                a,b=ids3//7%7,ids3%7
                p=ids3//49
                q=task.turns[p,a]
                path=torch.stack([p,q,task.turns[q,b]],1)
                truths=labels.view(-1,6)
                hits=path==truths[:,[0,1,4]]
                turns=torch.stack([a,b],1)==truths[:,[2,5]]
                totals[:4]+=torch.stack([hits.float().sum()/3,turns.float().sum()/2,
                                         hits.all(1).float().sum(),torch.ones_like(a).sum()])
                old,gt=task.make(x[ids],y[ids],True)
                totals[4:]+=stats(task,model(old),gt)[:,:3].sum(0)
    dist.all_reduce(totals)
    v=(totals/totals[3]).tolist()
    return dict(examples=int(totals[3]),pose=v[0],action=v[1],path=v[2],pair_first=v[4],pair_second=v[5],pair_action=v[6])


def main(args):
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    world=dist.get_world_size()
    torch.manual_seed(176)
    task=Motion('cuda')
    model=SpatialReader(args.base,args.initial,task).cuda()
    restore_heads(model,args.initial)
    net=DDP(model,device_ids=[rank],broadcast_buffers=False)
    x,y=load(args.data,'train'+str(rank%4))
    x=x[rank//4::max(1,world//4)]
    validation=load(args.data,'val')
    params=[p for p in model.backbone.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([dict(params=params,lr=1.4e-5),dict(params=model.head.parameters(),lr=.00045)],fused=True)
    lr=torch.optim.lr_scheduler.OneCycleLR(opt,[1.4e-5,.00045],total_steps=args.steps,pct_start=.08)
    best=-1
    args.out.mkdir(parents=True,exist_ok=True)
    start=time.time()
    for step in range(args.steps+1):
        if step%150==0 or step==args.steps:
            v=evaluate(model,task,1,validation,4,rank,world,args.batch)
            score=v['path']+v['pose']+.25*v['pair_action']
            if rank==0:
                info=dict(step=step,world=world,validation=v,elapsed=round(time.time()-start,2))
                print(json.dumps(info),flush=True)
                if score>best:
                    save(model,args.out/'best',info)
                    best=score
            dist.barrier()
        if step==args.steps: break
        net.train()
        torch.cuda.manual_seed(883782+step*world+rank)
        batch=x[torch.randint(len(x),(args.batch,),device='cuda')]
        pairs,target=render(task,batch,0,.45+.55*min(1,step/300))
        opt.zero_grad(set_to_none=True)
        pred=net(pairs)
        path_id=target[::2,0]*49+target[::2,2]*7+target[1::2,2]
        objective=loss(task,pred,target)+.20*F.cross_entropy(trajectory(pred,task.turns),path_id)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        if rank==0 and (step%50==0 or step==2):
            print(step,round(objective.item(),4),round(time.time()-start,1),flush=True)
    del net,model,opt,params,pred,objective
    torch.cuda.empty_cache()
    test=load(args.data,'test')
    for variant,folder in [('original',args.initial),('selected',args.out/'best')]:
        model=SpatialReader(args.base,folder,task).cuda()
        restore_heads(model,folder)
        result=evaluate(model,task,2,test,4,rank,world,args.batch)
        if rank==0:
            print(variant,result,flush=True)
            (args.out/(variant+'.json')).write_text(json.dumps(result,indent=2))
        del model
    dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['base','initial','data','out']:
        p.add_argument(key,type=Path)
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--batch',type=int,default=8)
    main(p.parse_args())
