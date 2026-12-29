"""Train Qwen readout, correspondence and multi-view memory on disjoint camera groups."""
import argparse, json, os, time
import torch
from torch import nn
from torch.nn import functional as F
from spatial_tokens import OUT, TRAIN, VAL
from shared_camera_gpu import limit,usage

def load(file):
    return torch.load(file,weights_only=True,map_location='cpu')

class TokenMemory(nn.Module):
    def __init__(self,branch=0):
        super().__init__()
        self.branch=branch
        dim=5120 if branch==0 else 2560
        self.proj=nn.Sequential(nn.LayerNorm(dim),nn.Dropout(.18),nn.Linear(dim,96),
                                nn.LayerNorm(96),nn.GELU(),nn.Dropout(.1))
        self.local=nn.Linear(96,7)
        self.key=nn.Linear(96,32)
        self.attend=nn.Sequential(nn.Linear(96+7+2,48),nn.SiLU(),nn.Linear(48,1))
        self.adjust=nn.Sequential(nn.Linear(96,32),nn.SiLU(),nn.Linear(32,6))
        self.register_buffer('rotate',torch.stack([torch.arange(9).view(3,3).rot90(k).flatten() for k in range(4)]))
    def encode(self,x):
        if self.branch==1:x=x[...,:2560]
        elif self.branch==2:x=x[...,2560:]
        h=self.proj(x.float())
        return h,self.local(h).float(),F.normalize(self.key(h).float(),dim=-1)
    def fuse(self,h,logit,quality):
        # h is [group, view, sticker, channel]. Compare each visit with the others.
        p=logit.softmax(-1)
        agree=(p[...,:6]*p[...,:6].mean(1,keepdim=True)).sum(-1,keepdim=True)
        features=torch.cat([h,p,agree,agree.mean(2,keepdim=True).expand_as(agree)],-1)
        score=self.attend(features).float().squeeze(-1)+quality.clamp_min(1e-7).log()
        weight=score.softmax(1)[...,None]
        return (weight*logit[...,:6]).sum(1)+self.adjust((weight*h).sum(1)).float()

def bank(groups):
    xs=[];ys=[];mapids=[];truth=[];offset=0
    for group in groups:
        d=load(OUT/f'real{group}.pt')
        a=load(OUT/f'target{group}.pt')
        x=d['tokens'][a['index']]
        xs.append(x);ys.append(a['y'])
        for f in range(6):
            idx=torch.where(a['face']==f)[0]
            if len(idx)<2:continue
            mapids.append((idx[:,None]+offset)*9+a['perm'][idx])
            truth.append(a['truth'][f])
        offset+=len(x)
    # Draw views from each face independently of clip lengths.
    padded=torch.stack([t[torch.arange(128)%len(t)] for t in mapids])
    return [v.cuda() for v in (torch.cat(xs),torch.cat(ys),padded,torch.stack(truth))]

def observations(b,n):
    x,y,m,t=b
    groups=torch.randint(len(t),(n,),device='cuda')
    ids=m[groups[:,None],torch.randint(128,(n,4),device='cuda')]
    return x.flatten(0,1)[ids],y.flatten()[ids],t[groups]

def train(rank,steps):
    os.umask(0o077)
    torch.set_num_threads(1)
    limit(1536)
    seed=63104+rank
    torch.manual_seed(seed)
    training=bank(TRAIN)
    valid=bank(VAL)
    branch=[0,1,2,0,1,2,0,0][rank]
    align_weight=[.20,.20,.20,.05,.05,.05,.35,.0][rank]
    sim=[load(OUT/f'sim{j}.pt') for j in range(8) if j%2==rank%2]
    sx,sy=[torch.cat([r[k] for r in sim]).cuda() for k in ('tokens','labels')]
    model=TokenMemory(branch).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.03)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0012,total_steps=steps,pct_start=.10)
    start=time.monotonic()
    val_x,val_y,val_ref=observations(valid,96)
    best=float('inf')
    print('train',len(training[0]),'val',len(valid[0]),'sim',len(sx),'branch',branch,flush=True)
    for step in range(1,steps+1):
        model.train()
        x,y,truth=observations(training,16)
        idx=torch.randint(len(sx),(32,),device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h,local,key=model.encode(torch.cat([x.flatten(0,1),sx[idx]]))
            gt=torch.cat([y.flatten(0,1),sy[idx]]).long()
            ce=F.cross_entropy(local.flatten(0,1),gt.flatten(),label_smoothing=.012)
            h,local,key=[a[:64].unflatten(0,(16,4)) for a in (h,local,key)]
            # The aligned pair is the positive, the other three quarter turns are negatives.
            rotations=key[:,1:,model.rotate]
            similarity=(key[:,0,None,None]*rotations).sum(-1).mean(-1)
            relative=-F.log_softmax(similarity*10,-1)[...,0].mean()
            fused=model.fuse(h,local,(1-local.softmax(-1)[...,6]).clamp_min(.02))
            state=F.cross_entropy(fused.flatten(0,1),truth.flatten(),label_smoothing=.008)
            loss=ce+.65*state+align_weight*relative
        optimizer.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step();scheduler.step()
        if step%100==0 or step in (10,steps):
            model.eval()
            with torch.no_grad():
                _,single,_=model.encode(valid[0])
                vh,vl,vk=model.encode(val_x)
                pooled=model.fuse(vh,vl,1-vl.softmax(-1)[...,6])
                score=float(F.cross_entropy(single.flatten(0,1),valid[1].long().flatten())+
                            F.cross_entropy(pooled.flatten(0,1),val_ref.flatten()))
                err=int(((single.argmax(-1)!=valid[1])&(valid[1]!=6)).sum())
                mr=int((pooled.argmax(-1)!=val_ref).sum())
                print(step,round(float(loss),4),round(score,4),err,mr,round(time.monotonic()-start,1),flush=True)
                if score<best:
                    best=score
                    chosen=dict(step=step,val_loss=score,visible_errors=err,visible=int((valid[1]!=6).sum()),
                                aligned_errors=mr,aligned_count=val_ref.numel())
                    torch.save(dict(branch=branch,weights=model.state_dict()),OUT/f'head{rank}.pt')
    meta=dict(rank=rank,steps=steps,seed=seed,branch=branch,alignment_weight=align_weight,
              train=TRAIN,val=VAL,selected=chosen,device=usage(),seconds=round(time.monotonic()-start,1))
    (OUT/f'head{rank}.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('rank',type=int)
    p.add_argument('--steps',type=int,default=1000)
    args=p.parse_args()
    train(args.rank,args.steps)
