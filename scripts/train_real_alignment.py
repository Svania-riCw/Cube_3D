"""Fit the 24-pose alignment residual on verified physical cube recordings."""
import argparse
import copy
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from active_spatial_memory import ActiveMemory, ADAPTIVE
from eval_spatial_memory import decide, ORDER
from real_sticker_data import TRAIN, VAL, TEST, trials, reference
from shared_camera_gpu import limit, usage
from train_spatial_alignment import features, posterior


def clips(args,i):
    return torch.load(args.cache/f'{i:02}.pt',map_location=args.device,weights_only=True)


@torch.no_grad()
def dataset(args, model, ids):
    # Previous writes come from the original model, never the verified state.
    paths=trials(args.live)
    rows=[]
    net=model.net
    for i in ids:
        truth=torch.as_tensor(reference(paths[i]).copy(),device=args.device).flatten()
        possible=F.one_hot(truth[net.address],6).float()
        state=None
        for obs in clips(args,i):
            encoded=net.observe(obs)
            inputs=features(net,obs,encoded,state)
            state,_,_=model.scan(obs,state)
            # Supervise only unambiguous front views, using known colors as
            # offline labels. Motion logits and the alignment model do not
            # participate in matching the target orientation.
            prob=encoded[1][0,:,1].softmax(-1)
            vis=obs['visibility'][0,:,1].float().clamp(0,1)
            scores=torch.einsum('tsc,psc,ts->tp',prob,possible,vis)
            top,idx=scores.topk(2,dim=1)
            good=(top[:,0]>4.5)&((top[:,0]-top[:,1])>.65)
            rows.append(dict(**{k:v[0] for k,v in inputs.items()},target=idx[:,0],mask=good,
                             valid=torch.ones_like(good)))
    data={k:pad_sequence([r[k] for r in rows],batch_first=True) for k in rows[0]}
    if not data['mask'].any():
        raise ValueError('No unambiguous view labels')
    data['prior']=distribution(model,data).exp()
    print('groups',ids,'windows',len(rows),'supervised',int(data['mask'].sum()),'of',int(data['valid'].sum()),flush=True)
    return data


def distribution(model,batch):
    unary,action=model.align(batch['x'],batch['unary'],batch['action'])
    # Neutral padded steps marginalize to the same constant for all 24 poses.
    unary=unary*batch['valid'][...,None]
    return posterior(unary,action,model.net.transition)


@torch.no_grad()
def evaluate(model,batch):
    logp=distribution(model,batch)
    mask=batch['mask']
    labels=batch['target'][mask]
    pred=logp[mask]
    return dict(views=len(labels),errors=int((pred.argmax(-1)!=labels).sum()),
                nll=float(F.nll_loss(pred,labels)))


@torch.no_grad()
def replay(args,model,ids):
    paths=trials(args.live)
    results={}
    for i in ids:
        state=first=None
        for obs in clips(args,i):
            state,score,support=model.scan(obs,state)
            proposal=decide(score[0].cpu().numpy(),support[0].cpu().numpy(),**ADAPTIVE)
            if proposal and first is None:
                first=proposal[0]
        truth=json.loads(paths[i].with_suffix('.scan.json').read_text())['solution']['state']
        raw=''.join(ORDER[c] if w>0 else '?' for c,w in zip(score[0].argmax(-1).tolist(),support[0].tolist()))
        results[str(i)]=dict(written=54-raw.count('?'),matches=sum(a==b for a,b in zip(raw,truth)),
                             proposed=first is not None,correct=first==truth)
    return results


def run(args):
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.manual_seed(5817)
    if args.device=='cuda':
        limit(1536)
    args.out.mkdir(exist_ok=True,parents=True)
    model=ActiveMemory(args.memory,args.align,args.device)
    if args.test:
        results=replay(args,model,TEST)
        print(results,flush=True)
        (args.out/'real_test.json').write_text(json.dumps(results,indent=2)+'\n')
        return
    valid=(args.fold,) if args.fold else VAL
    training=tuple(i for i in TRAIN+VAL if i not in valid)
    train=dataset(args,model,training)
    val=dataset(args,model,valid)
    initial=evaluate(model,val)
    report=dict(anchor=args.anchor,steps=args.steps,before=initial,training=training,validation=valid,validation_before=replay(args,model,valid),
                supervised=int(train['mask'].sum()),train_views=int(train['valid'].sum()))
    best,selected,checkpoint=initial,0,copy.deepcopy(model.align.state_dict())
    model.align.train()
    opt=torch.optim.AdamW(model.align.parameters(),lr=.0007)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps)
    for step in range(1,args.steps+1):
        index=torch.randint(len(train['x']),(24,),device=args.device)
        batch={k:v[index] for k,v in train.items()}
        logp=distribution(model,batch)
        costs=-logp.gather(-1,batch['target'][...,None]).squeeze(-1)
        loss=(costs*batch['mask']).sum()/batch['mask'].sum().clamp_min(1)
        kl=F.kl_div(logp,batch['prior'],reduction='none').sum(-1)
        loss+=args.anchor*(kl*batch['valid']).sum()/batch['valid'].sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.align.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step%25==0 or step==args.steps:
            result=evaluate(model,val)
            if (step==args.steps if args.fold else (result['errors'],result['nll']) < (best['errors'],best['nll'])):
                best,selected,checkpoint=result,step,copy.deepcopy(model.align.state_dict())
            if step%100==0:
                print(step,result,flush=True)
    model.align.load_state_dict(checkpoint)
    model.align.eval()
    report.update(selected_step=selected,selected=best,validation_after=replay(args,model,valid))
    if args.device=='cuda':
        report.update(gpu=usage())
    torch.save({k:v.cpu() for k,v in checkpoint.items()},args.out/'align.pt')
    (args.out/'alignment.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('live','cache','memory','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--align',type=Path,default=Path('models/cube_vlm/spatial54/align.pt'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--steps',type=int,default=400)
    p.add_argument('--anchor',type=float,default=.2)
    p.add_argument('--fold',type=int,choices=TRAIN+VAL,help='Hold one group out. Evaluate only at the fixed final step.')
    p.add_argument('--test',action='store_true')
    run(p.parse_args())
