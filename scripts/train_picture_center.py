"""Fine-tune a whole-face scorer on correct and randomly rotated centers."""
import argparse
import os
from pathlib import Path
import random
import sys
import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from picture_center import make_scorer, pair


class FaceSet(Dataset):
    def __init__(self,folder,train):
        self.train = train
        self.files = sorted(folder.rglob('*.JPEG'))

    def __len__(self):
        return len(self.files)

    def __getitem__(self,i):
        rng = random if self.train else random.Random(i)
        a = cv2.imread(str(self.files[i]))
        h,w = a.shape[:2]
        n = int(min(h,w)*rng.uniform(.65,1))
        x,y = rng.randint(0,w-n),rng.randint(0,h-n)
        a = cv2.resize(a[y:y+n,x:x+n,::-1],(216,216))
        a = np.rot90(a,rng.randrange(4))
        if rng.random()<.5:
            a = a[:,::-1]
        gap = rng.choice((0,1,2,3,4,4,5,6))
        t = a.reshape(3,72,3,72,3).transpose(0,2,1,3,4).reshape(9,72,72,3)
        return np.stack([cv2.resize(p[gap:72-gap,gap:72-gap],(64,64)) for p in t])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=16)
    args=p.parse_args()
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl')
    cv2.setNumThreads(0)
    random.seed(326+local)
    torch.manual_seed(326+local)
    loaders=[]
    for split in ('train','val'):
        ds=FaceSet(args.data/split,split=='train')
        loaders.append(DataLoader(ds, batch_size=48, num_workers=2,
            sampler=DistributedSampler(ds,shuffle=ds.train),pin_memory=True,persistent_workers=True))
    net=DDP(make_scorer(True).cuda(),device_ids=[local])
    opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs*len(loaders[0]))
    best=-1
    for epoch in range(args.epochs):
        for train,loader in zip((True,False),loaders):
            net.train(train)
            loader.sampler.set_epoch(epoch)
            stats=torch.zeros(3,device='cuda')
            val_rng=torch.Generator(device='cuda').manual_seed(110+local)
            for batch in loader:
                x=batch.cuda(non_blocking=True).float()/255
                opts=dict(device='cuda',generator=None if train else val_rng)
                gains=.78+.44*torch.rand(len(x),9,1,1,1,**opts)
                tint=.92+.16*torch.rand(len(x),9,1,1,3,**opts)
                offset=.12*torch.rand(len(x),9,1,1,1,**opts)-.06
                x=(x*gains*tint+offset).clamp(0,1)
                x=x.view(-1,3,3,64,64,3).permute(0,5,1,3,2,4).reshape(-1,3,192,192)
                with torch.set_grad_enabled(train):
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        true,wrong=net(pair(x,random.choice((1,2,3)) if train else 1)).float().chunk(2)
                    diff=true-wrong
                    loss=F.softplus(-diff).mean()
                if train:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
                stats += torch.stack([loss.detach()*len(x),(diff>0).sum(),loss.new_tensor(len(x))])
            dist.all_reduce(stats)
            loss,acc=(stats[:2]/stats[2]).tolist()
            if local==0:
                print(f'epoch={epoch+1} train={train} loss={loss:.5f} accuracy={acc:.5f}',flush=True)
                if not train and acc>best:
                    best=acc
                    tmp=args.output.with_suffix('.tmp')
                    torch.save(dict(model=net.module.state_dict(),epoch=epoch+1,val_accuracy=acc),tmp)
                    tmp.replace(args.output)
    dist.destroy_process_group()

if __name__=='__main__':
    main()
