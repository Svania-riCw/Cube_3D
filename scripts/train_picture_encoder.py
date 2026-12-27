"""Run with torchrun --standalone --nproc-per-node=N scripts/train_picture_encoder.py."""
import argparse
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from picture_encoder import PictureEncoder
from supercube_model import generate_supercube_scramble


class Cubes(Dataset):
    def __init__(self, folder, seed, training):
        self.files = sorted(f for f in Path(folder).rglob('*') if f.suffix.lower() in ('.jpeg','.jpg','.png'))
        random.Random(seed).shuffle(self.files)
        self.seed, self.training = seed, training
        if len(self.files) < 6:
            raise ValueError(f'Need six or more images in {folder}')

    def __len__(self):
        return len(self.files) // 6

    def __getitem__(self, idx):
        rng = random if self.training else random.Random(self.seed + idx)
        state, _ = generate_supercube_scramble(20, rng)
        tiles = []
        for path in self.files[6*idx:6*idx+6]:
            a = cv2.imread(str(path))
            h, w = a.shape[:2]
            size = int(min(h,w) * rng.uniform(.74,1.0))
            y, x = rng.randrange(h-size+1), rng.randrange(w-size+1)
            crop = cv2.resize(a[y:y+size,x:x+size], (336,336))
            if rng.random() < .5:
                crop = crop[:,::-1]
            tiles.extend(crop.reshape(3,112,3,112,3).transpose(0,2,1,3,4).reshape(9,112,112,3))
        gap = rng.randrange(10)
        result = np.empty((54,112,112,3), np.uint8)
        for j,(k,o) in enumerate(zip(state.tile_ids,state.oris)):
            src = tiles[k][gap:112-gap,gap:112-gap,::-1]
            result[j] = cv2.resize(np.rot90(src, -o), (112,112))
        return result, np.array(state.tile_ids), np.array(state.oris)


def objectives(output, ids, rot):
    b = len(ids)
    sem, edge, logits = output
    # Ground truth is used only here, after prediction. Restore edge labels to
    # home order so every true seam competes against all 215 other sides.
    face = ids // 9
    affinity = sem.view(b,54,-1) @ sem.view(b,54,-1).transpose(1,2)
    diag = torch.eye(54, device=ids.device, dtype=torch.bool)
    same = (face[:,:,None] == face[:,None,:]) & ~diag
    logp = (affinity / .1).masked_fill(diag, -1e4).log_softmax(-1)
    grouping = -(logp * same).sum(-1).mean() / 8
    sides = torch.arange(4, device=ids.device)
    target = (ids[:,:,None]*4 + (sides-rot[:,:,None])%4).flatten(1)
    aligned = edge.view(b,216,-1).gather(1,target.argsort(1)[:,:,None].expand(-1,-1,edge.size(-1)))
    pair = aligned @ aligned.transpose(1,2)
    pos = torch.arange(54,device=ids.device)
    left = pos[pos%3 != 2] * 4 + 1
    top = pos[pos%9 < 6] * 4 + 2
    a, c = torch.cat((left,top)), torch.cat((left+6,top+10))
    src, dst = torch.cat((a,c)), torch.cat((c,a))
    scores = (pair[:,src] / .07).masked_fill(src[:,None] == torch.arange(216,device=ids.device), -1e4)
    match = F.cross_entropy(scores.flatten(0,1), dst.repeat(b))
    rotation = F.cross_entropy(logits,rot.flatten())
    return match + .45*grouping + .2*rotation, (scores.argmax(-1) == dst).float().mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch', type=int, default=4)
    args = parser.parse_args()
    rank = int(os.environ.get('LOCAL_RANK',0))
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    torch.manual_seed(201)
    random.seed(201+rank)
    cv2.setNumThreads(0)
    net = PictureEncoder().cuda()
    ddp = DistributedDataParallel(net, device_ids=[rank], broadcast_buffers=False)
    loaders = []
    for split in ('train','val'):
        ds = Cubes(args.data/split, 93, split=='train')
        loader = DataLoader(ds, batch_size=args.batch, sampler=DistributedSampler(ds, shuffle=ds.training),
                            num_workers=2, pin_memory=True, persistent_workers=not ds.training)
        loaders.append(loader)
    opt = torch.optim.AdamW([{'params':[p for p in net.encoder.parameters() if p.requires_grad], 'lr':1e-5},
                             {'params':[p for k,p in net.named_parameters() if not k.startswith('encoder.')], 'lr':4e-4}],
                            weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs*len(loaders[0]))
    best = -1
    if rank == 0:
        print('GPUs', dist.get_world_size(),torch.cuda.get_device_name(), 'images', [len(l.dataset.files) for l in loaders], flush=True)
    for epoch in range(args.epochs):
        for train, loader in zip((True,False), loaders):
            ddp.train(train)
            loader.sampler.set_epoch(epoch)
            if train:
                random.Random(221+epoch).shuffle(loader.dataset.files)
            stats = torch.zeros(3, device='cuda')
            start = time.time()
            for x, ids, rot in loader:
                x = x.cuda(non_blocking=True).flatten(0,1).permute(0,3,1,2).float()/255
                if train:
                    x = (x * (.75+.5*torch.rand(len(x),3,1,1,device='cuda')) +
                         .08*torch.randn(len(x),1,1,1,device='cuda')).clamp(0,1)
                with torch.set_grad_enabled(train):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        out = ddp(x)
                    loss, acc = objectives(out, ids.cuda(),rot.cuda())
                if train:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                    opt.step()
                    schedule.step()
                stats += torch.stack([loss.detach(),acc,acc.new_tensor(1)]) * len(ids)
            dist.all_reduce(stats)
            loss, acc = (stats[:2]/stats[2]).tolist()
            if rank==0:
                print(f'epoch={epoch+1} train={train} loss={loss:.4f} seam_top1={acc:.5f} seconds={time.time()-start:.1f}', flush=True)
                if not train and acc>best:
                    best=acc
                    tmp = args.output.with_suffix('.tmp')
                    torch.save({'parameters':{k:p.detach().cpu() for k,p in net.named_parameters() if p.requires_grad},
                                'epoch':epoch+1,'val_top1':acc},tmp)
                    tmp.replace(args.output)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
