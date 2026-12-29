"""Localize four ordered corners directly from the full image with a Qwen3-VL readout."""
from pathlib import Path
import os,time,json,argparse
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from cube_vlm import Reader
from pose_metrics import metrics,label


def handheld_face(image, target, rng, solid):
    """Repaint a labeled face, then simulate a close-up on a widescreen camera."""
    import cv2
    from generate_yolo_dataset import PALETTES, TEX_SIZE, _render_face_texture

    quad = np.asarray(target[1:], np.float32).reshape(4, 2) * 320
    palette = list(rng.choice(PALETTES))
    color = rng.choice(palette)
    colors = [color] * 6 if solid else [color] * 5 + palette[:2]
    texture = _render_face_texture(rng, colors, stickerless=rng.random() < .45,
                                   shade=rng.uniform(.55, 1.12))
    if rng.random() < .4:
        x = rng.randrange(TEX_SIZE)
        cv2.ellipse(texture, (x, TEX_SIZE), (rng.randint(12, 30), rng.randint(23, 61)),
                    0, 0, 360, (116, 154, 219), -1, cv2.LINE_AA)
    src = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]) * TEX_SIZE
    painted = image.copy()
    cv2.warpPerspective(texture[:, :, ::-1], cv2.getPerspectiveTransform(src, quad),
                        (320, 320), dst=painted, borderMode=cv2.BORDER_TRANSPARENT)
    scale = np.float32([.75, 1]) * rng.uniform(105, 289) / np.ptp(quad, axis=0).max()
    extent = np.ptp(quad, axis=0) * scale
    offset = np.float32([rng.uniform(4, 316 - d) for d in extent]) - quad.min(0) * scale
    affine = np.column_stack([np.diag(scale), offset])
    image = cv2.warpAffine(painted, affine, (320, 320), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < .4:
        image = cv2.blur(image, (rng.choice([3, 5, 7]), 3))
    return image, [1] + ((quad * scale + offset) / 320).flatten().tolist()


class PoseTask:
    prompt='Find the front face of the Rubik’s cube. Locate top left, top right, bottom right and bottom left corners.'
    grid=(10,10)


class Features(Reader):
    visual_only=False

    @torch.no_grad()
    def forward(self,x):
        n=len(x)
        if self.visual_only:
            merged,stack=self.backbone.get_base_model().visual(self.patchify(x).bfloat16(),grid_thw=self.grid.repeat(n,1))
            return torch.cat([stack[0],merged],-1).view(n,100,-1)
        out=self.backbone(input_ids=self.tokens.expand(n,-1),position_ids=self.pos.expand(-1,n,-1),
                          image_grid_thw=self.grid.repeat(n,1),pixel_values=self.patchify(x).bfloat16(),
                          use_cache=False,output_hidden_states=True)
        # Early spatial features retain detail, later layers supply semantics.
        return torch.cat([out.hidden_states[i][:,-101:-1] for i in (1,-1)],-1)


class Corners(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,192),nn.GELU())
        self.conv=nn.Sequential(nn.Conv2d(192,192,3,padding=1),nn.GroupNorm(12,192),nn.GELU(),
                                nn.Conv2d(192,128,3,padding=1),nn.GroupNorm(8,128),nn.GELU())
        self.logits=nn.Conv2d(128,4*16,1)
        self.present=nn.Sequential(nn.AdaptiveMaxPool2d(1),nn.Flatten(),nn.Linear(128,1))
        a=(torch.arange(40)+.5)/40
        self.register_buffer('xy',torch.stack(torch.meshgrid(a,a,indexing='xy'),-1).reshape(-1,2))

    def forward(self,x):
        h=self.project(x.float()).transpose(1,2).reshape(len(x),192,10,10)
        z=self.conv(h)
        scores=F.pixel_shuffle(self.logits(z),4).flatten(2)
        return self.present(z),scores

    def decode(self,output):
        seen,scores=output
        return torch.cat([seen.sigmoid(),((scores*1.6).softmax(-1)@self.xy).flatten(1)],1)


def train(args):
    import cv2
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    size=dist.get_world_size()
    cv2.setNumThreads(1)
    torch.manual_seed(1513)
    encoder=Features(args.base,task=PoseTask()).cuda().eval()
    encoder.visual_only=args.visual_only
    def extract(split):
        import random
        paths=sorted((args.data/'images'/split).glob('*.jpg'))[rank::size]
        imgs=[]; targets=[]
        extra = []
        rng = random.Random(1709 + rank + 1000 * (split == 'val'))
        for path in paths:
            img=cv2.imread(str(path))
            imgs.append(cv2.resize(img,(320,320),interpolation=cv2.INTER_AREA)[:,:,::-1])
            targets.append(label(args.data/'labels'/split/(path.stem+'.txt')))
            if args.handheld and targets[-1][0]:
                for solid in (True, False):
                    extra.append(handheld_face(imgs[-1], targets[-1], rng, solid))
        if split == 'train':
            for image, target in extra:
                imgs.append(image)
                targets.append(target)
        elif extra:
            # Keep the standard validation split identical across runs.
            extra_images, extra_targets = zip(*extra)
            batch = torch.tensor(np.stack(extra_images), device='cuda')
            extra_features = torch.cat([encoder(chunk) for chunk in batch.split(12)])
            handheld_val.append((extra_features, torch.tensor(extra_targets, device='cuda')))
        x=torch.tensor(np.stack(imgs),device='cuda')
        feats=torch.cat([encoder(chunk) for chunk in x.split(12)])
        return feats,torch.tensor(targets,device='cuda'),x
    args.out.mkdir(exist_ok=True,parents=True)
    start=time.time()
    handheld_val = []
    x,y,_=extract('train')
    vx,vy,images=extract('val')
    if not rank:print('features',x.shape,'time',time.time()-start,flush=True)
    head=Corners(x.shape[-1]).cuda()
    if args.initial:
        head.load_state_dict(torch.load(args.initial, map_location='cpu', weights_only=True))
    def check_handheld():
        features, truth = handheld_val[0]
        with torch.no_grad():
            pred = head.decode(head(features))
            errors = (pred[:, 1:] - truth[:, 1:]).reshape(-1, 4, 2).norm(dim=2) * 320
            good = (pred[:, 0] >= .5) & (errors.amax(1) < 10)
            totals = torch.stack([errors.mean(1).sum(), good.sum(), truth[:, 0].sum()])
            dist.all_reduce(totals)
            error, hits, count = totals.tolist()
            return dict(images=int(count), mean_px=error/count, all_under_10px=int(hits))
    if handheld_val:
        before = check_handheld()
    model=DDP(head,device_ids=[rank],broadcast_buffers=False)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,args.lr,total_steps=args.steps,pct_start=.1)
    torch.cuda.manual_seed(310+rank)
    for step in range(args.steps):
        ids=torch.randint(len(x),(24,),device='cuda')
        target=y[ids]
        pts=target[:,1:].reshape(-1,4,1,2)
        dist2=(head.xy-pts).square().sum(-1)
        soft=(-dist2/(2*.022**2)).softmax(-1)
        conf,scores=model(x[ids])
        ce=-(scores.log_softmax(-1)*soft).sum(-1).mean(1)
        error=((scores.softmax(-1)@head.xy)-pts.squeeze(2)).abs().mean((1,2))
        loss=((ce+4*error)*target[:,0]).mean()+.4*F.binary_cross_entropy_with_logits(conf[:,0],target[:,0])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if not rank and step%100==0:print(step,float(loss),round(time.time()-start,1),flush=True)
    head.eval()
    with torch.no_grad():
        out=head.decode(head(vx))
        gather=[torch.empty_like(out) for _ in range(size)]
        dist.all_gather(gather,out)
        truth=[torch.empty_like(vy) for _ in range(size)]
        dist.all_gather(truth,vy)
        train_count = torch.tensor(len(x), device='cuda')
        dist.all_reduce(train_count)
        if handheld_val:
            after = check_handheld()
        if not rank:
            elapsed=[]
            for i in range(35):
                torch.cuda.synchronize()
                t=time.perf_counter()
                head.decode(head(encoder(images[i:i+1]))).cpu()
                elapsed.append((time.perf_counter()-t)*1000)
            result=metrics(torch.cat(truth).cpu().numpy(),torch.cat(gather).cpu().numpy(),elapsed[5:])
            result.update(steps=args.steps,world=size,train_images=train_count.item(),head_params=sum(p.numel() for p in head.parameters()))
            if handheld_val:
                result.update(handheld_before=before, handheld_after=after)
            print(result,flush=True)
            torch.save(head.state_dict(),args.out/'corners.pt')
            (args.out/'vlm.json').write_text(json.dumps(result,indent=2))
    dist.barrier()
    dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('base','data','out'):p.add_argument(key,type=Path)
    p.add_argument('--visual-only',action='store_true')
    p.add_argument('--handheld',action='store_true')
    p.add_argument('--initial',type=Path)
    p.add_argument('--lr',type=float,default=.0015)
    p.add_argument('--steps',type=int,default=500)
    train(p.parse_args())
