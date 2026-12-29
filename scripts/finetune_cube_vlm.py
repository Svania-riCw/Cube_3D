"""Time-bounded high-resolution curriculum. Use torchrun, one worker per GPU."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from cube_vlm import Reader, data
from train_cube_vlm import evaluate


def augment(x,y):
    """Change face orientation jointly with labels, then perturb the camera response."""
    rot = int(torch.randint(4, ()).item())
    x = x.rot90(rot,(1,2))
    y = y.reshape(-1,3,3).rot90(rot,(1,2)).reshape(-1,9)
    a = torch.empty((len(x),1,1,1),device=x.device).uniform_(.90,1.10)
    wb = torch.empty((len(x),1,1,3),device=x.device).uniform_(.965,1.035)
    return (x.float()*a*wb).round().clamp_(0,255).byte(),y


def train(args):
    rank = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(.43)
    torch.set_num_threads(2)
    torch.manual_seed(875)
    dist.init_process_group('nccl')
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    latest = out/'progress.pt'
    resume = torch.load(latest,map_location='cpu',weights_only=True) if latest.is_file() else None
    adapter = out/resume['slot'] if resume else args.initial
    reader = Reader(args.model, adapter, size=192, train_adapter=True, joint=args.joint).cuda()
    net = DistributedDataParallel(reader,device_ids=[rank],broadcast_buffers=False)
    params = [p for p in reader.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=args.lr,weight_decay=.01,fused=True)
    start = time.time()
    best = (-1.,-1.)
    step = 0
    if resume:
        opt.load_state_dict(resume['opt'])
        best,step,start = resume['best'],resume['step'],resume['start']
    if rank==0:
        print('192px','joint' if args.joint else 'single',world,'GPUs',sum(p.numel() for p in params),'trainable',
              'deadline',time.ctime(args.deadline),'start step',step,flush=True)
    x,y = [a.cuda() for a in data(args.data, 'train'+str(rank))]
    vx,vy = [a.cuda() for a in data(args.data, 'val')]
    # All shards have equal lengths; every rank takes the same number of steps.
    assert len(x)%args.batch==0 and args.batch%6==0
    per_epoch = len(x)//args.batch
    ids = None
    stop = torch.zeros((),dtype=torch.int,device='cuda')
    while True:
        if rank==0:
            stop.fill_(time.time()>=args.deadline or step>=args.max_steps)
        dist.broadcast(stop,0)
        final = bool(stop.item())
        if step%args.interval==0 or final:
            if rank==0:
                metrics=evaluate(reader,vx,vy,args.batch)
                print('validation',step,metrics,'time',time.ctime(),flush=True)
                score=(metrics['cube'],metrics['cell'])
                if score>best:
                    best=score
                    reader.backbone.save_pretrained(out/'best',save_embedding_layers=False)
                    (out/'best'/'training.json').write_text(json.dumps(dict(
                        step=step,validation=metrics,world=world,batch=args.batch,
                        examples=step*world*args.batch,size=192,joint=args.joint),indent=2))
                # Alternate slots, so interruptions leave a consistent adapter+optimizer pair.
                slot='last-b' if resume and resume['slot']=='last-a' else 'last-a'
                reader.backbone.save_pretrained(out/slot,save_embedding_layers=False)
                resume=dict(best=best,slot=slot,step=step,start=start,opt=opt.state_dict())
                torch.save(resume,out/'progress.tmp')
                (out/'progress.tmp').replace(latest)
                with (out/'validation.jsonl').open('a') as f:
                    print(json.dumps(dict(time=time.time(),step=step,**metrics)),file=f)
            dist.barrier(device_ids=[rank])
        if final:
            break
        if ids is None or step%per_epoch==0:
            seed = 28571+world*(step//per_epoch)+rank
            cubes = torch.randperm(len(x)//6,device='cuda',generator=torch.Generator('cuda').manual_seed(seed))
            ids = (6*cubes[:,None]+torch.arange(6,device='cuda')).flatten()
        idx = ids.view(-1,args.batch)[step%per_epoch]
        torch.manual_seed(21753+world*step+rank)
        images,labels = augment(x[idx],y[idx])
        decay = min(1.,(time.time()-start)/max(1,args.deadline-start))
        lr = args.lr*min(1.,(step+1)/50)*(.1+.9*(1+math.cos(math.pi*decay))/2)
        for group in opt.param_groups:
            group['lr']=lr
        net.train()
        opt.zero_grad(set_to_none=True)
        logits=net(images)
        ce=F.cross_entropy(logits.flatten(0,1),labels.flatten(),reduction='none')
        # Mild hard-example emphasis, without ignoring correctly identified cells.
        loss=(ce*(1+.7*(1-torch.exp(-ce.detach())))).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        step+=1
        if rank==0 and (step<=3 or step%25==0):
            print(time.ctime(),'step',step,'epoch',round(step/per_epoch,3),'loss',round(loss.item(),5),
                  'lr',round(lr,8),'peak_GB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
    dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','data','initial','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--joint',action='store_true')
    p.add_argument('--deadline',type=int,required=True,help='Unix timestamp, last update before validation')
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--max-steps',type=int,default=15000)
    p.add_argument('--interval',type=int,default=200)
    p.add_argument('--lr',type=float,default=.000055)
    train(p.parse_args())
