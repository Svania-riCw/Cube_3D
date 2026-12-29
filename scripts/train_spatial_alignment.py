"""Learn rigid alignment from agreement with other views, excluding the query itself."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch import distributed as dist, nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from temporal_cube import smooth_path
from train_spatial_memory import CubeMemory, load, slice_batch


def posterior(unary, action, trans):
    """Log marginal over 24 orientations, with legal moves only."""
    inverse = trans.argsort(0)
    left = [unary[:, 0]]
    right = [torch.zeros_like(left[0])]
    for t in range(action.shape[1]):
        left.append(unary[:, t+1] + torch.logsumexp(left[-1][:, inverse] + action[:, t, None], -1))
        back = right[-1] + unary[:, -1-t]
        right.append(torch.logsumexp(back[:, trans] + action[:, -1-t, None], -1))
    return (torch.stack(left, 1) + torch.stack(right[::-1], 1)).log_softmax(-1)


def features(net, batch, obs, previous=None):
    _, local, quality, avg = obs
    center = (avg[:, :, 4, net.front] + .025).log()
    unary = .5 * (batch['pose'] + batch['motion']) + center
    action = .5 * (batch['action'] + batch['turns'])
    path, _ = smooth_path(unary, action, net.transition)
    logp = posterior(unary*.7, action*.7, net.transition)
    confidence = logp.gather(-1, path.unsqueeze(-1)).exp()
    votes = torch.cat([local.softmax(-1)*quality, quality], -1).sum(2)
    votes = votes * confidence.unsqueeze(-1)
    # Remove the observation's own vote before matching its four possible rolls.
    b, t = path.shape
    index = net.address[path][..., None].expand(-1, -1, -1, 7)
    own = votes.new_zeros(b, t, 54, 7).scatter_(2, index, votes)
    others = own.sum(1, keepdim=True) - own
    if previous is not None:
        others = others + previous[:, None, :, -7:]
    atlas = others[:, :, net.address]
    support = atlas[..., -1].clamp_min(0.)
    known = atlas[..., :-1] / support.clamp_min(1e-4)[..., None]
    similarity = (avg[:, :, None] * known).sum(-1)
    weight = support.clamp_max(1) * quality.sum(2).squeeze(-1)[:, :, None].clamp_max(1)
    match = weight * similarity
    miss = weight * (1 - similarity)
    def relative(scores):
        return (scores - scores.amax(-1, keepdim=True)).clamp_min(-24.) / 6.
    def best_roll(x):
        return x.unflatten(-1, (6, 4)).amax(-1, keepdim=True).expand(-1,-1,-1,4).flatten(-2)
    margin = (match-miss).sum(-1)
    x = torch.stack([relative(batch['pose']), relative(batch['motion']), center,
                     logp.clamp_min(-30)/6, logp.exp(), match.sum(-1), miss.sum(-1),
                     match.amax(-1), miss.amax(-1), margin-best_roll(margin),
                     best_roll(logp.exp()), support.mean(-1).log1p()], -1)
    return dict(x=x, unary=unary, action=action)


class Align(nn.Module):
    def __init__(self):
        super().__init__()
        self.compare = nn.Sequential(nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.adjust = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1))
        self.temperature = nn.Parameter(torch.zeros(()))

    def forward(self, x, unary, action):
        h = self.compare(x)
        best = h.amax(2, keepdim=True).expand_as(h)
        face = h.unflatten(2, (6, 4)).amax(3, keepdim=True).repeat_interleave(4, 3).flatten(2, 3)
        residual = self.adjust(torch.cat([h, face, best], -1)).squeeze(-1)
        return unary + residual, action * self.temperature.exp()


def align_scan(net, align, batch, previous=None):
    obs = net.observe(batch)
    inputs = features(net, batch, obs, previous)
    unary, action = align(**inputs)
    path, _ = smooth_path(unary, action, net.transition)
    confidence = posterior(unary, action, net.transition).gather(-1, path[..., None]).exp()
    h, local, quality, avg = obs
    obs = h, local, quality * confidence[..., None, None].square(), avg
    state = net.update_memory(obs, path, previous)[:, -1].contiguous()
    scores, support = net.read_memory(state)
    return state, scores, support, path, confidence.squeeze(-1)


def frozen(weights, device="cuda"):
    net = CubeMemory(structured=True).to(device).eval().requires_grad_(False)
    net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    return net


@torch.no_grad()
def prepare(net, bank):
    parts = []
    for i in range(0, len(bank['truth']), 128):
        batch = slice_batch(bank, slice(i, i+128))
        ref = batch.pop('reference')
        batch.pop('truth')
        parts.append(dict(**features(net, batch, net.observe(batch)), target=ref))
    return {k: torch.cat([row[k] for row in parts]) for k in parts[0]}


@torch.no_grad()
def validate(net, align, data):
    args = {k:v for k,v in data.items() if k!='target'}
    unary, action = align(**args)
    counts = [data['target'].new_tensor(data['target'].numel())]
    for u, a in [(args['unary'], args['action']), (unary, action)]:
        path, _ = smooth_path(u, a, net.transition)
        counts.append((path!=data['target']).sum())
    total = torch.stack(counts)
    dist.all_reduce(total)
    return dict(zip(('views', 'baseline_errors', 'alignment_errors'), total.tolist()))


def run(args):
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.manual_seed(20811 + rank)
    dist.init_process_group('nccl')
    assert dist.get_world_size() == 8
    args.out.mkdir(parents=True, exist_ok=True)
    net = frozen(args.weights)
    train = prepare(net, load(args.cache, 'train', rank))
    val = prepare(net, load(args.cache, 'val_random', rank))
    model = Align().cuda()
    ddp = DDP(model, device_ids=[rank])
    opt = torch.optim.AdamW(model.parameters(), fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, .003, args.steps, pct_start=.1)
    best = float('inf')
    start = time.monotonic()
    for step in range(1, args.steps+1):
        idx = torch.randint(len(train['x']), (args.batch,), device='cuda')
        batch = slice_batch(train, idx)
        target = batch.pop('target')
        unary, action = ddp(**batch)
        logp = posterior(unary, action, net.transition)
        loss = -logp.gather(-1, target[..., None]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1, args.steps) or step % 100 == 0:
            stats = validate(net, model, val)
            if rank == 0:
                print(step, loss.item(), stats, round(time.monotonic()-start, 1), flush=True)
                if stats['alignment_errors'] < best:
                    best = stats['alignment_errors']
                    selected = dict(step=step, validation=stats, steps=args.steps, batch=args.batch*8,
                                    parameters=sum(p.numel() for p in model.parameters()), clips=len(train['x'])*8)
                    torch.save(model.state_dict(), args.out/'align.pt')
    dist.barrier(device_ids=[rank])
    model.load_state_dict(torch.load(args.out/'align.pt', map_location='cpu', weights_only=True))
    for split in ('test_random','test_guided'):
        stats = validate(net, model, prepare(net, load(args.cache, split, rank)))
        if rank == 0:
            selected[split] = stats
            print(split, stats, flush=True)
    if rank == 0:
        (args.out/'alignment.json').write_text(json.dumps(selected, indent=2)+'\n')
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('cache', 'weights', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch', type=int, default=128)
    run(parser.parse_args())
