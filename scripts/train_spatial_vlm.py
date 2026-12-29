"""Train Qwen3-VL adapters for paired-view pose change or cubie consistency."""
import argparse
from pathlib import Path
import json
import os
import time
import math

import torch
from torch import nn
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from cube_vlm import Reader, data
from spatial_views import Motion, Logic, POSES, ACTIONS


class SpatialReader(Reader):
    def __init__(self, model, initial, task):
        super().__init__(model, initial, train_adapter=True, task=task)
        self.mode = task.title
        dim = self.readout.shape[-1]
        if self.mode=='motion':
            # Share a spatial encoder between both frames. Preserve token
            # position so the model can distinguish up/down and left/right.
            self.head=nn.ModuleDict({
                'patch':nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,64),nn.GELU()),
                'view':nn.Sequential(nn.LayerNorm(16*64),nn.Linear(16*64,256),nn.GELU()),
                'pose':nn.Linear(256,24),
                'delta':nn.Sequential(nn.LayerNorm(768),nn.Linear(768,192),nn.GELU(),nn.Linear(192,7))
            })
            self.register_buffer('transitions',task.turns)
        else:
            # Relational input retains sticker order (clockwise triples),
            # plus evidence that the same physical piece occurs twice.
            self.head=nn.ModuleDict({
                'edge':nn.Sequential(nn.Linear(36,64),nn.GELU(),nn.Linear(64,2)),
                'corner':nn.Sequential(nn.Linear(216,96),nn.GELU(),nn.Linear(96,2)),
                'assembly':nn.Sequential(nn.Linear(40,64),nn.GELU(),nn.Linear(64,2))
            })

    def forward(self, image):
        n = len(image)
        h = self.backbone(input_ids=self.tokens.expand(n,-1),position_ids=self.pos.expand(-1,n,-1),
                          image_grid_thw=self.grid.repeat(n,1),pixel_values=self.patchify(image).bfloat16(),
                          use_cache=False).last_hidden_state.float()
        if self.mode=='motion':
            cells=self.head['patch'](h[:,-33:-1]).view(n,4,2,4,-1)
            paired=cells.permute(0,2,1,3,4).reshape(n,2,-1)
            a,b=self.head['view'](paired).unbind(1)
            pa,pb=self.head['pose'](a),self.head['pose'](b)
            action=self.head['delta'](torch.cat([a,b,b-a],1))
            # Marginalize over all 24 initial poses consistent with each move.
            coupled=torch.logsumexp(pa.log_softmax(1)[:,:,None]+pb.log_softmax(1)[:,self.transitions],1)
            return pa,pb,action+coupled
        p=F.linear(h[:,-49:-1],self.readout.float()).softmax(-1)
        a,b=p[:,:24].reshape(n,12,2,6).unbind(2)
        c,d,e=p[:,24:].reshape(n,8,3,6).unbind(2)
        pairs=a.unsqueeze(-1)*b.unsqueeze(-2)
        triples=c[:,:,:,None,None]*d[:,:,None,:,None]*e[:,:,None,None,:]
        local=torch.cat([self.head['edge'](pairs.flatten(2)),self.head['corner'](triples.flatten(2))],1)
        def duplicate(z):
            # Compare pair/triple membership independently of orientation.
            overlap=z@z.transpose(1,2)
            return overlap.masked_fill(torch.eye(z.size(1),device=z.device,dtype=torch.bool),0).amax(2)
        repeats=torch.cat([duplicate(a+b)/2,duplicate(c+d+e)/3],1)
        descriptor=torch.cat([local.softmax(-1)[:,:,0].sort(1).values,repeats.sort(1).values],1)
        return self.head['assembly'](descriptor),local


def stats(task,pred,gt):
    if task.title=='motion':
        correct=torch.stack([a.argmax(-1)==gt[:,i] for i,a in enumerate(pred)],1)
        return torch.cat([correct,correct.all(1,keepdim=True)],1).float()
    correct=pred[0].argmax(1)==gt[:,0]
    valid=gt[:,0]==1
    local=pred[1].argmax(-1)==gt[:,1:]
    return torch.stack([correct,correct&valid,valid,correct&~valid,~valid,local.float().mean(1)],1).float()


def loss(task,pred,gt):
    if task.title=='motion':
        a,b,c=[F.cross_entropy(p,gt[:,j]) for j,p in enumerate(pred)]
        # Supervise the visible face and the camera-up axis separately, too.
        poses=torch.as_tensor(POSES,device=gt.device)
        aux=0.
        for logits,lab in zip(pred[:2],gt.T[:2]):
            for axis in range(2):
                mapping=F.one_hot(poses[:,axis],6).float()
                aux=aux+F.nll_loss((logits.softmax(1)@mapping).clamp_min(1e-8).log(),poses[lab,axis])
        return (a+b+2*c+aux*.5)/6
    return F.cross_entropy(pred[0],gt[:,0])+.6*F.cross_entropy(pred[1].flatten(0,1),gt[:,1:].flatten(),weight=pred[1].new_tensor([2.8,1.]))


@torch.no_grad()
def evaluate(net,task,x,y,batch,repeats):
    net.eval()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(3718)
        totals=[]
        for _ in range(repeats):
            for a,b in zip(x.split(batch),y.split(batch)):
                im,target=task.make(a,b,True)
                totals.append(stats(task,net(im),target))
        results=torch.cat(totals)
        v=results.mean(0).tolist()
        if task.title=='motion':
            metrics=dict(front_up_first=v[0],front_up_second=v[1],action=v[2],all_correct=v[3])
        else:
            metrics=dict(assembly=v[0],accept_correct=v[1]/max(v[2],1e-8),
                         reject_misrotated=v[3]/max(v[4],1e-8),piece=v[5])
        return dict(examples=len(results),**metrics)


def load(folder,split):
    x,y=data(folder,split)
    return x.reshape(-1,6,96,96,3).cuda(),y.reshape(-1,6,9).cuda()


def save(net,path,info):
    net.backbone.save_pretrained(path,save_embedding_layers=False)
    heads={'head':net.head.state_dict()}
    torch.save(heads,path/'heads.pt')
    (path/'metrics.json').write_text(json.dumps(info,indent=2)+'\n')


def restore_heads(net,folder):
    heads=torch.load(folder/'heads.pt',map_location='cpu',weights_only=True)
    for key,weights in heads.items():
        getattr(net,key).load_state_dict(weights)


def run(args):
    rank=int(os.environ.get('LOCAL_RANK',0))
    world=int(os.environ.get('WORLD_SIZE',1))
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(.44)
    torch.set_num_threads(2)
    torch.manual_seed(838)
    if world>1:
        dist.init_process_group('nccl')
    task=(Motion if args.task=='motion' else Logic)('cuda')
    folder=args.out
    folder.mkdir(parents=True,exist_ok=True)
    prog=folder/'resume.pt'
    previous=torch.load(prog,weights_only=True,map_location='cpu') if prog.is_file() else None
    if args.test:
        best=folder/'best'
        net=SpatialReader(args.model,best,task).cuda()
        restore_heads(net,best)
        task.eval_bank=2
        x,y=load(args.data,'test')
        result=evaluate(net,task,x,y,args.batch,4)
        (folder/'test.json').write_text(json.dumps(result,indent=2)+'\n')
        print('test',result,flush=True)
        return
    adapter=folder/previous['slot'] if previous else args.initial
    net=SpatialReader(args.model,adapter,task).cuda()
    if previous:
        restore_heads(net,adapter)
    wrapped=DistributedDataParallel(net,device_ids=[rank],broadcast_buffers=False) if world>1 else net
    adapter_params=[p for p in net.backbone.parameters() if p.requires_grad]
    heads=list(net.head.parameters())
    opt=torch.optim.AdamW([dict(params=adapter_params),dict(params=heads)],fused=True,weight_decay=.01)
    start=time.time()
    step=0
    best=-1
    if previous:
        step,best,start=previous['step'],previous['best'],previous['start']
        opt.load_state_dict(previous['optimizer'])
    x,y=load(args.data,'train'+str(rank))
    vx,vy=load(args.data,'val')
    if rank==0:
        print(time.ctime(),args.task,'world',world,'start',step,'per GPU',len(x),'deadline',time.ctime(args.deadline),flush=True)
    stop=torch.zeros((),device='cuda',dtype=torch.int)
    while True:
        if rank==0:
            stop.fill_(step>=args.steps or time.time()>=args.deadline)
        if world>1:
            dist.broadcast(stop,0)
        final=bool(stop.item())
        if step%args.interval==0 or final:
            if rank==0:
                result=evaluate(net,task,vx,vy,args.batch,4)
                score=(result['action']+.5*result['all_correct'] if args.task=='motion'
                       else result['accept_correct']+result['reject_misrotated'])
                info=dict(time=time.ctime(),step=step,task=args.task,world=world,validation=result)
                print(json.dumps(info),flush=True)
                with (folder/'validation.jsonl').open('a') as f:
                    print(json.dumps(info),file=f)
                if score>best:
                    best=score
                    save(net,folder/'best',info)
                slot='recent-b' if previous and previous['slot']=='recent-a' else 'recent-a'
                save(net,folder/slot,info)
                previous=dict(slot=slot,step=step,start=start,best=best,optimizer=opt.state_dict())
                torch.save(previous,folder/'resume.tmp')
                (folder/'resume.tmp').replace(prog)
            if world>1:
                dist.barrier(device_ids=[rank])
        if final:
            break
        torch.cuda.manual_seed(437812+step*world+rank)
        idx=torch.randint(len(x),(args.batch,),device='cuda')
        if args.task=='motion':
            task.difficulty=.15 if step<400 else .38 if step<1400 else .62
        inputs,target=task.make(x[idx],y[idx])
        ratio=min(1.,max(0.,(time.time()-start)/max(1,args.deadline-start)))
        factor=min(1.,(step+1)/40)*(.12+.88*(1+math.cos(math.pi*ratio))/2)
        opt.param_groups[0]['lr']=(.000045 if args.task=='motion' else .000008)*factor
        opt.param_groups[1]['lr']=.0025*factor
        wrapped.train()
        opt.zero_grad(set_to_none=True)
        pred=wrapped(inputs)
        value=loss(task,pred,target)
        value.backward()
        torch.nn.utils.clip_grad_norm_(adapter_params+heads,1.,error_if_nonfinite=True)
        opt.step()
        step+=1
        if rank==0 and (step<4 or step%25==0):
            print(time.ctime(),'step',step,'loss',round(value.item(),5),'peak_GB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
    if world>1:
        dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['motion','logic'])
    for name in ['model','data','initial','out']:
        p.add_argument(name,type=Path)
    p.add_argument('--deadline',type=int,default=0)
    p.add_argument('--test',action='store_true')
    p.add_argument('--steps',type=int,default=20000)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--interval',type=int,default=200)
    run(p.parse_args())
