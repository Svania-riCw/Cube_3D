"""Train either geometry-only supervision or the separately labelled distillation run."""
import argparse
from pathlib import Path
import json, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import train_tiny_depth_net as v2

N=192

def conv(a,b,stride=1,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,k//2,bias=False),nn.BatchNorm2d(b),nn.SiLU())

class Block(nn.Module):
    def __init__(self,c,d=1):
        super().__init__()
        self.net=nn.Sequential(conv(c,c),nn.Conv2d(c,c,3,padding=d,dilation=d,bias=False),nn.BatchNorm2d(c))
    def forward(self,x):
        return F.silu(self.net(x)+x)

class TinyDepthNetV3(nn.Module):
    """RGB-only U-Net. Lateral links preserve shallow detail at every scale."""
    def __init__(self):
        super().__init__()
        self.e1=nn.Sequential(conv(3,24,2,5),Block(24))
        self.e2=nn.Sequential(conv(24,48,2),Block(48))
        self.e3=nn.Sequential(conv(48,96,2),Block(96))
        self.e4=nn.Sequential(conv(96,160,2),Block(160),Block(160,2))
        self.e5=nn.Sequential(conv(160,208,2),Block(208))
        self.up=nn.ModuleList(nn.Sequential(conv(a,b,1,1),nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False)) for a,b in [(208,160),(160,96),(96,48),(48,24)])
        self.refine=nn.ModuleList(conv(c,c) for c in [160,96,48,24])
        self.out=nn.Sequential(conv(24,24),nn.Conv2d(24,4,1),nn.PixelShuffle(2),nn.Sigmoid())
    def forward(self,x):
        a=self.e1((x-.5)*3)
        b=self.e2(a)
        c=self.e3(b)
        d=self.e4(c)
        y=self.e5(d)
        for up,ref,skip in zip(self.up,self.refine,(d,c,b,a)):
            y=ref(up(y)+skip)
        return self.out(y)

def loss_fn(p,y,m):
    # Preserve global relative depth and supervise edges and finite-difference normals.
    def mean(q,valid):return (q*valid).sum()/valid.sum().clamp_min(1)
    def normal(a):
        return F.normalize(torch.cat((a[:,:,:-1,1:]-a[:,:,:-1,:-1],a[:,:,1:,:-1]-a[:,:,:-1,:-1],torch.full_like(a[:,:,:-1,:-1],.06)),1),dim=1)
    p=p.float()
    e=p-y
    loss=mean(e.abs(),m)+.12*mean(1-(normal(p)*normal(y)).sum(1,keepdim=True),m[:,:,1:,:-1]*m[:,:,:-1,:-1]*m[:,:,:-1,1:])
    for s in (1,4,12):
        loss=loss+.36*(mean((e[:,:,:,s:]-e[:,:,:,:-s]).abs(),m[:,:,:,s:]*m[:,:,:,:-s])+mean((e[:,:,s:]-e[:,:,:-s]).abs(),m[:,:,s:]*m[:,:,:-s]))
    return loss

def load_data(root,distill):
    def glb(name):
        a=np.load(root/(name+'.npy'),mmap_mode='r')
        return torch.from_numpy(np.array(a))
    train,val=glb('train'),glb('val')
    labels=np.load(v2.REAL_RGBD_PATH)
    sensors=[]
    for name in ['diode','nyu']:
        x=torch.from_numpy(labels[name+'_rgb'].astype('f'))
        y=torch.from_numpy(labels[name+'_dep'].astype('f'))
        m=torch.from_numpy(labels[name+'_msk'].astype('f'))
        for chunk in torch.cat([x,y,m],1).split(100):
            sensors.append((F.interpolate(chunk,(N,N),mode='bilinear',align_corners=False).clamp(0,1)*255).round().byte())
    sensors=torch.cat(sensors)
    teacher=glb('teacher') if distill else None
    return train,sensors,teacher,val

def batch(data,ids,device):
    a,b,c,_=data
    n=len(ids)
    out=torch.empty((n,5,N,N),dtype=torch.uint8,pin_memory=True)
    out[:,4]=255
    offset=0
    for group in (a,b,c):
        if group is None:continue
        take=(ids>=offset)&(ids<offset+len(group))
        out[take,:group.size(1)]=group[ids[take]-offset]
        offset+=len(group)
    X=out.to(device,non_blocking=True).float()/255
    flip=torch.rand((n,1,1,1),device=device)<.5
    X=torch.where(flip,X.flip(-1),X)
    x=X[:,:3]
    x=(x*(.76+torch.rand((n,1,1,1),device=device)*.46)+.1*torch.rand((n,1,1,1),device=device)-.05).clamp(0,1)
    x=x*(.9+.2*torch.rand((n,3,1,1),device=device))
    return x.contiguous(memory_format=torch.channels_last),X[:,3:4],(X[:,4:5]>.99).float()

def train(args):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.085)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    dev='cuda'
    net=TinyDepthNetV3().to(dev,memory_format=torch.channels_last)
    if args.distill:
        net.load_state_dict(torch.load(args.root/'scratch.pt',map_location=dev,weights_only=True))
    data=load_data(args.root,args.distill)
    a,b,c,val=data
    total=len(a)+len(b)+(len(c) if c is not None else 0)
    name='distill' if args.distill else 'scratch'
    print(name,'params',sum(p.numel() for p in net.parameters()),'training examples',total,'validation',len(val))
    opt=torch.optim.AdamW(net.parameters(),lr=.0004 if args.distill else .001,weight_decay=.003,fused=True)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.00052 if args.distill else .0017,epochs=args.epochs,steps_per_epoch=total//args.batch,pct_start=.1)
    best=float('inf')
    start=time.monotonic()
    for epoch in range(args.epochs):
        net.train()
        for ids in torch.randperm(total)[:total//args.batch*args.batch].split(args.batch):
            x,y,m=batch(data,ids,dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):p=net(x)
            loss=loss_fn(p,y,m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            scheduler.step()
        net.eval()
        scores=[]
        with torch.no_grad():
            for v in val.split(args.batch):
                v=v.to(dev).float()/255
                scores.append(loss_fn(net(v[:,:3]),v[:,3:],torch.ones_like(v[:,3:])).item()*len(v))
        score=sum(scores)/len(val)
        print('epoch',epoch+1,'validation',round(score,5),'seconds',round(time.monotonic()-start,1),'peak MB',int(torch.cuda.max_memory_allocated()/1e6),flush=True)
        if score<best:
            best=score
            torch.save(net.state_dict(),args.root/(name+'.tmp.pt'))
            (args.root/(name+'.tmp.pt')).replace(args.root/(name+'.pt'))
    print('best',best)
    net.cpu().eval()
    net.load_state_dict(torch.load(args.root/(name+'.pt'),map_location='cpu',weights_only=True))
    torch.onnx.export(net,torch.zeros(1,3,N,N),str(args.root/(name+'.onnx')),opset_version=17,input_names=['rgb'],output_names=['depth'])
    print('exported',name)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--distill',action='store_true')
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--epochs',type=int,default=15)
    train(p.parse_args())
