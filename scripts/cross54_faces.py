"""Learn global roll from the co-occurrence statistics of scrambled stickers.
Four local rotations per face and known centre grouping are inductive biases.
Structure, compatibility and the 54 query/key read are learned. No legal-state
filter, 4096-way search, hand-coded adjacency, pose path or repair in forward.
"""
import os, time, json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

root=Path('.cube-local/cross54')
def permutations():
    from cube_model import apply_move
    tokens=''.join(chr(0x500+i) for i in range(54))
    return torch.tensor([[ord(c)-0x500 for c in apply_move(tokens,a+s)] for a in 'URFDLB' for s in ('',"'",'2')],device='cuda')
def boards(perm,n):
    b=torch.arange(54,device='cuda').expand(n,54)
    for a in torch.randint(18,(24,n),device='cuda'):
        b=b.gather(1,perm[a])
    return b//9

@torch.no_grad()
def fit_graph(y):
    # Recover groups of statistically dependent stickers, not given cubie IDs.
    n=len(y)
    x=F.one_hot(y,6).float().reshape(n,-1)
    pair=(x.T@x/n).reshape(54,6,54,6).transpose(1,2)
    marginal=x.mean(0).reshape(54,6)
    residual=pair-marginal[:,None,:,None]*marginal[None,:,None,:]
    strength=residual.abs().sum((2,3)).cpu()
    clusters={tuple((s>.35).nonzero().flatten().tolist()) for s in strength}
    groups=[torch.tensor(sorted(g for g in clusters if len(g)==i),device='cuda') for i in [2,3]]
    print('learned adjacency:',groups[0].shape,groups[1].shape)
    assert [len(k) for k in groups]==[12,8]
    assert len(torch.cat([v.flatten() for v in groups]).unique())==48
    return groups

def freq(y,idx):
    # Positive neural potentials initialised by empirical joint label frequency.
    k=idx.shape[1]
    code=(y[:,idx]*torch.tensor([6**i for i in reversed(range(k))],device='cuda')).sum(-1)
    c=F.one_hot(code,6**k).float().sum(0)
    return ((c+.1)/c.mean(1,keepdim=True)).log().reshape(len(idx),*([6]*k))

class FaceQueries(nn.Module):
    def __init__(self,rounds=5,triples=True):
        super().__init__()
        self.rounds=rounds
        self.triples=triples
        self.register_buffer('roll',torch.stack([torch.arange(9).view(3,3).rot90(k).flatten() for k in range(4)]))
        self.register_buffer('pairs',torch.zeros(12,2,dtype=torch.long))
        self.register_buffer('triplets',torch.zeros(8,3,dtype=torch.long))
        self.edge=nn.Parameter(torch.zeros(12,6,6))
        self.corner=nn.Parameter(torch.zeros(8,6,6,6))
        self.gain=nn.Parameter(torch.ones(rounds,2))
        self.query=nn.Parameter(torch.randn(54,64))
        self.key=nn.Parameter(torch.randn(6,4,9,64))
    @torch.no_grad()
    def init(self,y):
        pairs,triples=fit_graph(y)
        self.pairs.copy_(pairs)
        self.triplets.copy_(triples)
        self.edge.copy_(freq(y,pairs))
        self.corner.copy_(freq(y,triples))

    def orientations(self,p):
        b=len(p)
        x=p[:,:,self.roll,:].transpose(2,3).reshape(b,54,4,6)
        e=x[:,self.pairs]
        eprob=(e[:,:,0]@self.edge.sigmoid())@e[:,:,1].transpose(-1,-2)
        c=x[:,self.triplets]
        cp=(c[:,:,0]@self.corner.sigmoid().flatten(-2)).reshape(b,8,4,6,6)
        cp=c[:,:,1,None]@cp@c[:,:,2,None].transpose(-1,-2)
        ei=self.pairs//9
        ci=self.triplets//9
        # Coherent messages in each direction of every learned factor.
        ep=torch.stack([eprob,eprob.transpose(-1,-2)],2)
        cp=torch.stack([cp,cp.transpose(2,3),cp.permute(0,1,4,2,3)],2)
        src=torch.cat([ei.flatten(),ci.flatten()])
        inc=F.one_hot(src,6).T.float()
        em=p.new_zeros(b,12,2,4)
        cm=p.new_zeros(b,8,3,4)
        u=p.new_zeros(b,6,4)
        for k in range(self.rounds):
            ev=(u[:,ei]-em).softmax(-1)
            cv=(u[:,ci]-cm).softmax(-1)
            em=(ep*ev.flip(2).unsqueeze(-2)).sum(-1).clamp_min(1e-5).log()*self.gain[k,0]
            # Factors (a,b,c), (b,a,c), (c,a,b).
            f=cv[:,:,[1,0,0]]
            g=cv[:,:,[2,2,1]]
            cm=((cp*g[:,:,:,None,None,:]).sum(-1)*f[:,:,:,None,:]).sum(-1).clamp_min(1e-5).log()*self.gain[k,1]
            if not self.triples:cm=cm*0
            u=inc@torch.cat([em.flatten(1,2),cm.flatten(1,2)],1)
        return u

    def forward(self,p):
        u=self.orientations(p)
        aff=F.normalize(self.query,dim=-1)@F.normalize(self.key.flatten(0,2),dim=-1).T*30
        keys=aff.view(54,6,4,9)
        att=torch.einsum('bsr,asri->basi',u.softmax(-1),keys).flatten(-2).softmax(-1)
        pred=att@p.flatten(1,2)
        return pred,u,att,keys

def make(truth,net,noise):
    n=len(truth)
    roll=torch.randint(4,(n,6),device='cuda')
    idx=net.roll[roll]
    x=truth.view(n,6,9).gather(2,idx)
    y=F.one_hot(x,6).float()
    if noise:
        mix=torch.rand_like(y).softmax(-1)
        w=torch.rand(n,6,9,1,device='cuda')**5*.54
        bad=torch.rand(n,6,9,1,device='cuda')<.018
        other=F.one_hot(torch.randint(6,x.shape,device='cuda'),6).float()
        y=(1-w)*y+w*mix
        y=torch.where(bad,.36*y+.64*other,y)
    return y,(-roll)%4

@torch.no_grad()
def evaluate(net,x,truth):
    pred,u,att,_=net(x)
    correct=pred.argmax(-1)==truth
    return int(correct.all(1).sum()),round(float(correct.float().mean()),6)

def train():
    from shared_camera_gpu import limit,usage
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    limit(3600)
    torch.manual_seed(91626)
    torch.set_num_threads(1)
    start=time.monotonic()
    perm=permutations()
    level=[(4,True),(6,True),(9,True),(6,False)][rank]
    net=FaceQueries(*level).cuda()
    net.init(boards(perm,12288))
    with torch.random.fork_rng(devices=[rank]):
        torch.cuda.manual_seed(61267)
        truth=boards(perm,1024)
        clean,_=make(truth,net,False)
        noisy,_=make(truth,net,True)
    target=(torch.arange(6,device='cuda')[:,None,None]*9+net.roll[None]).flatten()
    steps=1000
    optim=torch.optim.AdamW([dict(params=[net.query,net.key]),dict(params=[net.edge,net.corner,net.gain])],fused=True,weight_decay=.001)
    sch=torch.optim.lr_scheduler.OneCycleLR(optim,[.07,.009],steps,pct_start=.1)
    best=(-1,-1)
    dest=root/'faces'
    dest.mkdir(exist_ok=True)
    for step in range(1,steps+1):
        y=boards(perm,256)
        x,r=make(y,net,step%2==0)
        pred,u,att,keys=net(x)
        # keys[destination, face, rotation, source]. Supervise the inverse read.
        # Each output face slot must select the corresponding rotated input tile.
        read_logits=keys.permute(0,2,1,3).reshape(6,9,4,54).transpose(1,2).reshape(-1,54)
        loss=F.cross_entropy(read_logits,target)+.2*F.cross_entropy(u.transpose(1,2),r)
        loss+=F.nll_loss(pred.clamp_min(1e-7).log().transpose(1,2),y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        optim.step()
        sch.step()
        if step in (1,25,50) or step%100==0:
            a=evaluate(net,clean,truth)
            b=evaluate(net,noisy,truth)
            print(step,round(time.monotonic()-start,1),round(float(loss),4),a,b,flush=True)
            score=a[0]+b[0],a[1]+b[1]
            if score>best:
                best=score
                cfg=dict(rounds=level[0],triples=level[1],step=step,clean=a,noisy=b)
                torch.save(dict(**cfg,weights=net.state_dict()),dest/f'{rank}.pt')
                (dest/f'{rank}.json').write_text(json.dumps(cfg))
    print('DONE',usage())
if __name__=='__main__':train()
