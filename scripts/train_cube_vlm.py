"""One torchrun process per GPU. Gradients are reduced only for the LoRA parameters."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from cube_vlm import Reader, data


@torch.no_grad()
def evaluate(reader, x, y, batch):
    reader.eval()
    logits = torch.cat([reader(a) for a in x.split(batch)])
    correct = logits.argmax(-1).eq(y)
    return {'cell': correct.float().mean().item(), 'face': correct.all(1).float().mean().item(),
            'cube': correct.view(-1,54).all(1).float().mean().item()}


def train(args):
    rank = int(os.getenv('LOCAL_RANK',0))
    world = int(os.getenv('WORLD_SIZE',1))
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(.43)
    torch.manual_seed(875)
    torch.set_num_threads(2)
    if world > 1:
        dist.init_process_group('nccl')
    def log(*msg):
        if rank == 0:
            print(*msg, flush=True)
    reader = Reader(args.model).cuda()
    params = [p for p in reader.parameters() if p.requires_grad]
    log('world', world, 'trainable',sum(p.numel() for p in params))
    net = DistributedDataParallel(reader,device_ids=[rank],broadcast_buffers=False) if world>1 else reader
    opt = torch.optim.AdamW(params,lr=args.lr,weight_decay=.01,fused=True)
    val_x, val_y = [a.cuda() for a in data(args.data, 'val')]
    if rank == 0:
        args.out.mkdir(parents=True,exist_ok=True)
        log('initial structured readout',evaluate(reader,val_x,val_y,args.batch))
    if world>1:
        dist.barrier(device_ids=[rank])
    x,y = [a.cuda() for a in data(args.data, 'train'+str(rank))]
    total = len(x)//args.batch if not args.steps else args.steps
    assert 0 < total <= len(x)//args.batch
    log('steps', total, 'global batch',args.batch*world)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=args.lr,total_steps=total,pct_start=.08)
    ids = torch.randperm(len(x),device='cuda',generator=torch.Generator('cuda').manual_seed(42+rank))
    best = -1
    t = time.monotonic()
    for step, idx in enumerate(ids[:total*args.batch].split(args.batch),1):
        net.train()
        opt.zero_grad(set_to_none=True)
        logits = net(x[idx])
        loss = F.cross_entropy(logits.flatten(0,1),y[idx].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if rank==0 and (step<=3 or step%20==0):
            log('step',step,'loss',round(loss.item(),4),'local_acc',round(logits.argmax(-1).eq(y[idx]).float().mean().item(),4),
                'elapsed',round(time.monotonic()-t,2),'peak_GB',round(torch.cuda.max_memory_allocated()/1e9,2))
        if step%100==0 or step==total or step==20:
            if rank == 0:
                metrics = evaluate(reader,val_x,val_y,args.batch)
                log('val',step,metrics)
                if metrics['cell']>best:
                    best = metrics['cell']
                    reader.backbone.save_pretrained(args.out,save_embedding_layers=False)
                    (args.out/'training.json').write_text(json.dumps(dict(step=step,world=world,batch=args.batch,
                        examples=step*world*args.batch,validation=metrics),indent=2))
            if world>1:
                dist.barrier(device_ids=[rank])
    if world>1:
        dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--steps',type=int)
    p.add_argument('--batch',type=int,default=48)
    p.add_argument('--lr',type=float,default=.00015)
    train(p.parse_args())
