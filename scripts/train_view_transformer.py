"""Learn rigid motion from Qwen3-VL patch tokens on a sequence of key and intermediate views."""
import argparse
import json
import os
from pathlib import Path

import torch
from torch import distributed as dist, nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from temporal_cube import Camera, smooth_path
from train_temporal_cube import images


class ViewTransformer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.patch = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 48), nn.GELU())
        self.view = nn.Sequential(nn.Linear(9 * 48, 192), nn.LayerNorm(192))
        self.local = nn.Conv1d(192, 192, 3, padding=1)
        self.position = nn.Parameter(torch.randn(1, 31, 192) * .02)
        self.temporal = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(192, 6, 384, .1, batch_first=True, norm_first=True),
            num_layers=2, norm=nn.LayerNorm(192), enable_nested_tensor=False)
        self.pose = nn.Linear(192, 24)
        self.action = nn.Sequential(nn.Linear(576, 192), nn.GELU(), nn.Linear(192, 7))
        self.center = nn.Linear(192, 6)

    def forward(self, tokens):
        code = self.view(self.patch(tokens).flatten(2))
        local = self.local(code.transpose(1, 2)).transpose(1, 2)
        h = self.temporal(code + local + self.position[:, :code.size(1)])
        triples = torch.cat([h[:, :-2:2], h[:, 1::2], h[:, 2::2]], -1)
        return self.pose(h[:, ::2]), self.action(triples), self.center(code[:, ::2])


@torch.no_grad()
def extract(reader, camera, atlas, length=16):
    features, poses, actions = [], [], []
    for cubes in atlas.split(8):
        clip, pose, action = camera.make(cubes.float(), length, hard=1.)
        frames = clip.flatten(0, 1).permute(0, 2, 3, 1)
        merged, stack = reader.backbone.get_base_model().visual(
            reader.patchify(frames).bfloat16(), grid_thw=reader.grid.repeat(len(frames), 1))
        tokens = torch.cat([stack[0], merged], -1)
        features.append(tokens.reshape(len(cubes), -1, 9, tokens.size(-1)))
        poses.append(pose)
        actions.append(action)
    return torch.cat(features), torch.cat(poses), torch.cat(actions)


@torch.no_grad()
def evaluate(model, bank, camera, length):
    model.eval()
    features, pose, action = bank
    pose, action = pose[:, :length], action[:, :length-1]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pi, ai, _ = model(features[:, :2*length-1])
    path, moves = smooth_path(pi.float(), ai.float(), camera.trans)
    hit = path.eq(pose)
    counts = torch.stack([pi.argmax(-1).eq(pose).sum(), ai.argmax(-1).eq(action).sum(),
                          hit.sum(), moves.eq(action).sum(), hit.all(1).sum(), pose.new_tensor(len(pose))])
    dist.all_reduce(counts)
    raw_pose, raw_move, poses, moves, full, total = counts.tolist()
    return dict(clips=total, frames=2*length-1, raw_pose=raw_pose/(total*length),
                raw_action=raw_move/(total*(length-1)), pose=poses/(total*length),
                action=moves/(total*(length-1)), path=full/total)


def train(args):
    from cube_vlm import Reader
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    world = dist.get_world_size()
    if world not in (4, 8):
        raise ValueError('Use four or eight workers')
    torch.manual_seed(54886 + rank)
    camera = Camera('cuda')
    reader = Reader(args.base).cuda().eval()
    shard = images(args.data, 'train' + str(rank % 4), rank // 4 if world == 8 else None)
    atlas = shard[torch.randperm(len(shard), device='cuda')[:args.clips]]
    features, poses, actions = extract(reader, camera, atlas)
    val = extract(reader, camera, images(args.data, 'val')[rank::world].repeat(4, 1, 1, 1))
    if rank == 0:
        print('encoded clips', len(atlas)*world, 'shape', features.shape, flush=True)
    model = ViewTransformer(features.size(-1)).cuda()
    net = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False)
    args.out.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, .001, args.steps, pct_start=.08)
    best = -1.
    for step in range(1, args.steps + 1):
        net.train()
        length = (8, 12, 16)[step % 3]
        start = (step // 3) % (17 - length)
        idx = torch.randint(len(atlas), (24,), device='cuda')
        target = poses[idx, start:start+length]
        action = actions[idx, start:start+length-1]
        clip = features[idx, 2*start:2*(start+length)-1]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pi, ai, center = net(clip)
            loss = (F.cross_entropy(pi.flatten(0, 1), target.flatten()) +
                    F.cross_entropy(ai.flatten(0, 1), action.flatten()) +
                    .5 * F.cross_entropy(center.flatten(0, 1), camera.front[target].flatten()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        schedule.step()
        if step % 150 == 0 or step == args.steps:
            result = evaluate(model, val, camera, 16)
            score = result['pose'] + result['action'] + .2 * result['path']
            if rank == 0:
                print(step, float(loss), result, flush=True)
                if score > best:
                    best = score
                    torch.save(model.state_dict(), args.out / 'next.pt')
                    (args.out / 'next.pt').replace(args.out / 'views.pt')
                    selected = dict(step=step, validation=result)
    dist.barrier()
    model.load_state_dict(torch.load(args.out / 'views.pt', map_location='cpu', weights_only=True))
    torch.cuda.manual_seed(781226 + rank)
    test = extract(reader, camera, images(args.data, 'test')[rank::world].repeat(4, 1, 1, 1))
    scores = [evaluate(model, test, camera, n) for n in (8, 12, 16)]
    if rank == 0:
        selected.update(steps=args.steps, world=world, train_clips=len(atlas)*world, test=scores)
        print(json.dumps(selected), flush=True)
        (args.out / 'views.json').write_text(json.dumps(selected, indent=2) + '\n')
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('base', 'data', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--clips', type=int, default=1024)
    train(parser.parse_args())
