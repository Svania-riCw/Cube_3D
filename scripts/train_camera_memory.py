"""Fine-tune structured 54-slot recall with legal scrambles and resampled camera colors."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from train_spatial_memory import CubeMemory
from train_sticker_adapter import data_for, samples, TRAIN, VAL


def pools(x,y):
    groups=[x[y==i] for i in range(6)]
    # Balanced lookup without discarding less frequent appearances.
    return torch.stack([g[torch.arange(2048,device=x.device)%len(g)] for g in groups])


@torch.no_grad()
def mix(model,truth,colors,views,roll_rate=.055):
    # Use camera stickers in physically valid positions. The association is known
    # in this controlled task. Test the readout, not the pose or detection model.
    dev=truth.device
    n=len(truth)
    shape=(n,views,54)
    index=torch.randint(colors.size(1),shape,device=dev)
    rgb=colors[truth[:,None],index].float()/255
    rgb=rgb*(1+.08*torch.randn(n,views,1,1,1,device=dev)+.023*torch.randn(n,1,1,1,3,device=dev))
    rgb=(rgb+.012*torch.randn_like(rgb)).clamp(0,1)
    # Some face visits arrive with the wrong roll. Never use labels to select
    # which observation survives the soft aggregation.
    rolls=torch.rand(n,views,6,1,1,1,device=dev)<roll_rate
    faces=rgb.reshape(n,views,6,9,25,3)
    rotated=faces[:,:,:,[6,3,0,7,4,1,8,5,2]]
    rgb=torch.where(rolls,rotated,faces).flatten(2,3)
    h=model.patch(torch.cat([rgb.flatten(-2),rgb.mean(-2),rgb.std(-2)],-1))
    prob=model.read_color(h).softmax(-1)
    # Train for variable support (a mixture of clear, weak and repeated views).
    support=(.025+torch.rand(*shape,1,device=dev)**2)
    support[:,1:]*=(torch.rand(n,views-1,6,1,device=dev)>.25).repeat_interleave(9,dim=2)
    return torch.cat([torch.cat([h,prob],-1)*support,support],-1).sum(1)


@torch.no_grad()
def evaluate(model,data):
    model.eval()
    metrics=[]
    for mem,target in data:
        score,_=model.read_memory(mem)
        error=score.argmax(-1)!=target
        metrics.append(dict(n=len(target),exact=int((~error.any(1)).sum()),wrong=int(error.sum()),
                            loss=float(F.cross_entropy(score.flatten(0,1),target.flatten()))))
    return metrics


def main(args):
    os.umask(0o077)
    args.out.mkdir(exist_ok=True,parents=True)
    dev=args.device
    torch.manual_seed(14435)
    torch.set_num_threads(args.threads)
    if dev=='cuda':
        print('GPU',torch.cuda.get_device_name(),flush=True)
        if args.limit_mib:
            from shared_camera_gpu import limit
            limit(args.limit_mib)
        else:
            torch.cuda.set_per_process_memory_fraction(.45)
    model=CubeMemory(structured=True)
    model.load_state_dict(torch.load(args.weights,weights_only=True,map_location='cpu'))
    merged=model.state_dict()
    merged.update(torch.load(args.reader,weights_only=True,map_location='cpu'))
    model.load_state_dict(merged)
    model.to(dev).eval().requires_grad_(False)
    training=pools(*data_for(args,TRAIN))
    held=pools(*data_for(args,VAL))
    def targets(name):
        return torch.tensor(np.load(args.atlas/(name+'-labels.npy')).reshape(-1,54),device=dev).long()
    physical=torch.cat([targets('train'+str(i)) for i in range(4)])
    val=targets('val').repeat(4,1)
    synth=torch.tensor(samples(np.load(args.atlas/'train0.npy',mmap_mode='r')[:384]).reshape(-1,25,3),device=dev)
    sim=pools(synth,physical[:384].flatten())
    checks=[(mix(model,val,source,v),val) for source,v in [(held,1),(held,3),(sim,3)]]
    base=evaluate(model,checks)
    def criterion(results):
        return sum(t['loss'] for t in results)
    best=criterion(base)
    chosen=dict(step=0,metrics=base)
    print('before',base,flush=True)
    torch.save(model.state_dict(),args.out/'camera54.pt')
    params=[]
    for module in (model.refine,model.structure):
        params.extend(module.requires_grad_(True).parameters())
    opt=torch.optim.AdamW(params,lr=.00025)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps)
    start=time.monotonic()
    for step in range(1,args.steps+1):
        model.train()
        truth=physical[torch.randint(len(physical),(args.batch,),device=dev)]
        state=mix(model,truth,sim if step%4==0 else training,1+(step*7)%5,args.roll_rate)
        logits,_=model.read_memory(state)
        loss=F.cross_entropy(logits.flatten(0,1),truth.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step==10 or step%100==0 or step==args.steps:
            results=evaluate(model,checks)
            print(step,round(time.monotonic()-start,1),results,flush=True)
            if criterion(results)<best:
                best=criterion(results)
                chosen=dict(step=step,metrics=results)
                torch.save(model.state_dict(),args.out/'pending.pt')
                (args.out/'pending.pt').replace(args.out/'camera54.pt')
    report=dict(device=dev,steps=args.steps,batch=args.batch,train_roll_rate=args.roll_rate,params=sum(p.numel() for p in params),
                train_states=len(physical),conditions=['real_1','real_3','synthetic_3'],before=base,selected=chosen)
    if dev=='cuda':
        from shared_camera_gpu import usage
        report['gpu']=usage()
    (args.out/'memory.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('live','cache','atlas','reader','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--weights',type=Path,default=Path('models/cube_vlm/spatial54/structured.pt'))
    p.add_argument('--steps',type=int,default=1800)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--limit-mib',type=int,default=0)
    p.add_argument('--skip-heldout',action='store_true')
    p.add_argument('--roll-rate',type=float,default=.055)
    args=p.parse_args()
    main(args)
    # Score only the frozen checkpoint after validation-based selection.
    if args.device=='cuda' and not args.skip_heldout:
        from eval_camera_memory import benchmark
        benchmark(args)
