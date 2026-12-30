"""Train query-based memory using only cached outputs of frozen image encoders.
Model.forward has no truth, pose reference, transition table, address table or solver.
"""
import argparse,os,time,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

FEATURES=('pose','motion','action','turns','prob','q','avg','h','code')
def features(b):
    return {k:b[k] for k in FEATURES}

def load(folder,split,n=4):
    parts=[torch.load(folder/f'{split}-{i}.pt',map_location='cpu',weights_only=True) for i in range(n)]
    return {k:torch.cat([p[k] for p in parts]).cuda() for k in parts[0]}

def targets(b):
    # Geometry is used for labelled supervision and for scoring only.
    from temporal_reconstruction import FACE,PERM
    import numpy as np
    slots=torch.tensor(FACE[:,None]*9+np.argsort(PERM,axis=1),device=b['ref'].device)
    b['addr']=slots[b['ref']].flatten(1)
    b['seen']=torch.zeros(len(b['truth']),54,device=slots.device,dtype=torch.bool).scatter_(1,b['addr'],True)
    b['truth']=b['truth'].long()
    return b

class Cross54(nn.Module):
    def __init__(self,mode='cross',hops=6):
        super().__init__()
        self.mode=mode
        self.hops=hops
        self.trans=nn.Parameter(torch.randn(7,24,24)*.02)
        self.center=nn.Parameter(torch.randn(6,24)*.02)
        self.mix=nn.Parameter(torch.tensor([.5,.5,1.,.5,.5]))
        self.query=nn.Parameter(torch.randn(54,64))
        self.key=nn.Parameter(torch.randn(24,9*64))
        self.context=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,16),nn.SiLU())
        self.value=nn.Sequential(nn.Linear(64+16+6+1,64),nn.SiLU(),nn.Linear(64,33))
        self.slot=nn.Parameter(torch.randn(1,54,48)*.02)
        self.fuse=nn.Linear(32+6+1,48)
        self.self_attn=nn.TransformerEncoderLayer(48,4,96,.05,batch_first=True,norm_first=True)
        self.read=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,6))

    @torch.no_grad()
    def init_dynamics(self,b):
        # Fit action-conditioned 24x24 transition and centre associations from
        # training clips. No geometric action table is supplied to the network.
        p=F.one_hot(b['ref'],24).float()
        a=(b['turns'].float()+b['action'].float()).softmax(-1)
        counts=torch.einsum('bta,bti,btj->aij',a,p[:,:-1],p[:,1:])
        self.trans.copy_((counts+.001).log())
        f=torch.einsum('btf,bti->fi',b['avg'][:,:,4].float(),p)
        self.center.copy_((f+.01).log())

    def predict_pose(self,b):
        u,v,w,x,y=self.mix
        c=b['avg'][:,:,4].float()@self.center.softmax(0)
        logits=u*b['pose'].float()+v*b['motion'].float()+w*(c.float()+.02).log()
        if not self.hops:return logits
        a=(x*b['action'].float()+y*b['turns'].float()).softmax(-1)
        T=(a@self.trans.softmax(-1).flatten(1)).view(*a.shape[:2],24,24).float()
        left=right=torch.zeros_like(logits)
        for _ in range(self.hops):
            left=F.pad((((logits+left)[:,:-1].softmax(-1).unsqueeze(-2)@T).squeeze(-2).float()+1e-6).log(),(0,0,1,0))
            right=F.pad(((T@(logits+right)[:,1:].softmax(-1).unsqueeze(-1)).squeeze(-1).float()+1e-6).log(),(0,0,0,1))
        return logits+left+right

    def attend(self,b,pose):
        B,t=pose.shape[:2]
        keys=(pose.softmax(-1)@self.key).view(B,t*9,64)
        # Supervise the key-to-query logits in addition to reading with QK^T.
        score=(F.normalize(self.query,dim=-1)@F.normalize(keys.float(),dim=-1).transpose(1,2)).float()*28.
        ctx=self.context(b['code'].float()).unsqueeze(2).expand(-1,-1,9,-1)
        p=b['prob'].float()
        q=b['q'].float()
        values=self.value(torch.cat([ctx,b['h'].float(),p,q[...,None]],-1)).float().flatten(1,2)
        bias=q.flatten(1).clamp_min(1e-4).log()+values[...,0].clamp(-3,3)
        val=torch.cat([p.flatten(1,2),values[...,1:]],-1)
        if self.mode=='hard':
            # Same learned slot classifier. Use one destination per observation,
            # then weighted averaging instead of a cross-attention read.
            idx=score.argmax(1)
            weights=F.one_hot(idx,54).transpose(1,2).float()*bias.exp()[:,None]
            weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-7)
        else:
            weights=(score+bias[:,None]).softmax(-1)
        pooled=(weights@val).float()
        prob=pooled[...,:6]
        support=score.amax(-1,keepdim=True)/28.
        slot=self.fuse(torch.cat([pooled,support],-1))+self.slot
        out=(prob+.0001).log()+self.read(self.self_attn(slot)).float()
        return out,score,weights

    def forward(self,b):
        pose=self.predict_pose(b)
        out,score,weights=self.attend(b,pose)
        return out,score,pose,weights

def metrics(logits,score,pose,w,b):
    pred=logits.argmax(-1)
    hit=pred.eq(b['truth'])
    seen=b['seen']
    complete=seen.all(1)
    address=score.argmax(1).eq(b['addr'])
    pick=b['addr'].gather(1,w.argmax(-1))
    retrieval=pick.eq(torch.arange(54,device=hit.device)[None])
    return dict(clips=len(hit),covered=int(complete.sum()),direct=int(hit.all(1).sum()),
        exact_covered=int((hit.all(1)&complete).sum()),correct=int(hit.sum()),seen=int(seen.sum()),
        correct_seen=int((hit&seen).sum()),retrieved=int((retrieval&seen).sum()),
        address_correct=int(address.sum()),address_total=address.numel(),
        pose_correct=int((pose.argmax(-1)==b['ref']).sum()),pose_total=pose.shape[0]*pose.shape[1])

def compact(m):
    return [m['exact_covered'],m['covered'],round(m['correct_seen']/m['seen'],5),
            round(m['retrieved']/m['seen'],5),round(m['pose_correct']/m['pose_total'],5)]

@torch.no_grad()
def evaluate(net,b):
    net.eval()
    return metrics(*net(features(b)),b)

def train(args):
    from shared_camera_gpu import usage,limit
    rank=int(os.getenv('LOCAL_RANK','0'))
    torch.cuda.set_device(rank)
    limit(5000)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    mode,hops=[('cross',6),('hard',6),('cross',0),('cross',12)][rank]
    seed=63002
    torch.manual_seed(seed)
    start=time.monotonic()
    out=Path('.cube-local/cross54')/args.name
    out.mkdir(exist_ok=True,parents=True)
    folder=Path(os.environ['CROSS_CACHE'])
    b=load(folder,'train')
    if args.extra:
        extra=load(folder,'extra')
        b={k:torch.cat([v,extra[k]]) for k,v in b.items()}
    b=targets(b)
    val=targets(load(folder,'val'))
    assert not set(map(bytes,b['truth'].byte().cpu().numpy())).intersection(map(bytes,val['truth'].byte().cpu().numpy()))
    net=Cross54(mode,hops).cuda()
    net.init_dynamics(b)
    print(rank,mode,hops,len(b['truth']),len(val['truth']),sum(p.numel() for p in net.parameters()),flush=True)
    optim=torch.optim.AdamW([dict(params=[net.query,net.key],lr=.085),
        dict(params=[p for k,p in net.named_parameters() if k not in ('query','key')],lr=.0018)],weight_decay=.01,fused=True)
    sch=torch.optim.lr_scheduler.OneCycleLR(optim,[.085,.0018],total_steps=args.steps,pct_start=.08)
    best=(-1,-1)
    for step in range(1,args.steps+1):
        net.train()
        ids=torch.randint(len(b['truth']),(args.batch,),device='cuda')
        sub={k:v[ids] for k,v in b.items()}
        optim.zero_grad(set_to_none=True)
        outp,score,pose,_=net(features(sub))
        address=F.cross_entropy(score,sub['addr'])
        truth=sub['truth'].masked_fill(~sub['seen'],-100)
        color=F.cross_entropy(outp.transpose(1,2),truth)
        loss=color+address+.5*F.cross_entropy(pose.transpose(1,2),sub['ref'])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        optim.step()
        sch.step()
        if step in (1,25,50,args.steps) or step%100==0:
            m=evaluate(net,val)
            print(step,round(time.monotonic()-start,2),round(float(loss),4),compact(m),flush=True)
            quality=m['exact_covered'],m['correct_seen']
            if quality>best:
                best=quality
                cfg=dict(mode=mode,hops=hops,step=step,seed=seed,metrics=m,train=len(b['truth']))
                torch.save(dict(**cfg,weights=net.state_dict()),out/f'{rank}.tmp')
                (out/f'{rank}.tmp').replace(out/f'{rank}.pt')
                (out/f'{rank}.json').write_text(json.dumps(cfg))
    print('DONE',usage())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='v1')
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--extra',action='store_true')
    train(p.parse_args())
