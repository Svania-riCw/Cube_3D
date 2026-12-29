"""Learn to write repeated views to 54 persistent, canonically addressed stickers."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from temporal_cube import smooth_path
from temporal_reconstruction import FACE, PERM, NEXT
from kociemba.pykociemba.facecube import FaceCube


class PieceContext(nn.Module):
    """Exchange information along real edges/corners and across a visible face."""
    def __init__(self):
        super().__init__()
        neighbors = np.repeat(np.arange(54)[:, None], 2, 1)
        for group in list(FaceCube.edgeFacelet) + list(FaceCube.cornerFacelet):
            for i, slot in enumerate(group):
                neighbors[slot] = [group[(i+1) % len(group)], group[i-1]]
        self.register_buffer('neighbors', torch.tensor(neighbors))
        self.register_buffer('face', torch.eye(6).repeat_interleave(9, 0))
        self.project = nn.Sequential(nn.Linear(77, 64), nn.LayerNorm(64), nn.SiLU())
        self.piece = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 64))
        self.global_context = nn.TransformerEncoderLayer(
            64, 4, 128, .05, batch_first=True, norm_first=True, activation='gelu')
        self.correct = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 6))

    def forward(self, mean, support):
        shape = mean.shape
        features = torch.cat([mean, support.log1p()], -1).reshape(-1, 54, 71)
        h = self.project(torch.cat([features, self.face.expand(len(features), -1, -1)], -1))
        partners = h[:, self.neighbors].flatten(2)
        same_face = h.view(-1, 6, 9, 64).mean(2).repeat_interleave(9, dim=1)
        h = h + self.piece(torch.cat([h, partners, same_face], -1))
        return self.correct(self.global_context(h)).reshape(*shape[:-1], 6)


class CubeMemory(nn.Module):
    def __init__(self, structured=False):
        super().__init__()
        # PERM maps canonical locations to camera positions. Invert for writes.
        addresses = FACE[:, None] * 9 + np.argsort(PERM, axis=1)
        self.register_buffer('address', torch.as_tensor(addresses))
        self.register_buffer('transition', torch.as_tensor(NEXT))
        self.register_buffer('front', torch.as_tensor(FACE))
        self.register_buffer('frontal', torch.tensor([0., 1., 0.]).view(1, 1, 3, 1, 1))
        self.patch = nn.Sequential(nn.Linear(81, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.context = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 24), nn.SiLU())
        self.read_color = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 6))
        self.write = nn.Sequential(nn.Linear(64 + 24 + 6 + 3, 64), nn.SiLU(), nn.Linear(64, 1))
        self.refine = nn.Sequential(nn.Linear(64 + 6 + 1, 64), nn.SiLU(), nn.Linear(64, 6))
        self.structure = PieceContext() if structured else None

    def observe(self, batch):
        rgb = batch['rgb'].float() / 255
        data = torch.cat([rgb.flatten(-2), rgb.mean(-2), rgb.std(-2)], -1)
        h = self.patch(data)
        logits = self.read_color(h).float()
        vis = batch['visibility'].float().unsqueeze(-1)
        weights = vis * (1 + self.frontal)
        probs = logits.softmax(-1)
        avg = (probs * weights).sum(2) / weights.sum(2).clamp_min(.01)
        context = self.context(batch['code'].float())[:, :, None, None, :]
        context = context.expand(*h.shape[:-1], -1)
        agreement = (probs * avg[:, :, None]).sum(-1, keepdim=True)
        features = torch.cat([h, context, probs, agreement, vis, self.frontal.expand_as(vis)], -1)
        quality = self.write(features).float().sigmoid() * vis
        return h.float(), logits, quality, avg

    @torch.no_grad()
    def estimate(self, batch, avg, mode):
        if mode == 'oracle':
            return batch['reference']
        pose, action = batch['pose'], batch['action']
        if mode == 'combined':
            pose = (pose + batch['motion']) * .5
            action = (action + batch['turns']) * .5
            pose = pose + (avg[:, :, 4, self.front] + .025).log()
        path, _ = smooth_path(pose, action, self.transition)
        return path

    def accumulate(self, features, pose):
        batch, length, _, channels = features.shape
        address = self.address[pose].unsqueeze(-1).expand(-1, -1, -1, channels)
        updates = features.new_zeros(batch, length, 54, channels)
        updates.scatter_add_(2, address, features)
        return updates.cumsum(1)

    def update_memory(self, obs, pose, previous=None):
        """Return one state per key view. Carry the last state to the next clip."""
        h, logits, quality, avg = obs
        # A mismatch between the read centre and the estimated front face lowers
        # the weight of every sticker in the proposed write.
        trust = avg[:, :, 4].gather(-1, self.front[pose].unsqueeze(-1))
        weight = quality * (.05 + trust[:, :, None, None])
        values = torch.cat([h, logits.softmax(-1)], -1)
        write = torch.cat([(values * weight).sum(2), weight.sum(2)], -1)
        memory = self.accumulate(write, pose)
        if previous is not None:
            memory = memory + previous[:, None]
        return memory

    def read_memory(self, memory):
        support = memory[..., -1:]
        mean = memory[..., :-1] / support.clamp_min(1e-5)
        residual = self.refine(torch.cat([mean, support.log1p()], -1)).float()
        scores = (mean[..., -6:] + 1e-5).log() + residual
        if self.structure is not None:
            scores = scores + self.structure(mean, support).float()
        return scores, support.squeeze(-1)

    def recall(self, obs, pose):
        return self.read_memory(self.update_memory(obs, pose))

    @torch.no_grad()
    def scan(self, batch, previous=None, mode='combined'):
        obs = self.observe(batch)
        path = self.estimate(batch, obs[-1], mode)
        state = self.update_memory(obs, path, previous)[:, -1].contiguous()
        scores, support = self.read_memory(state)
        return state, scores, support

    def forward(self, batch):
        obs = self.observe(batch)
        path = self.estimate(batch, obs[-1], 'combined')
        memory = self.update_memory(obs, path)
        scores, support = self.read_memory(memory[:, 3::4] if self.structure is not None else memory)
        return scores, support, obs[1]


def objective(net, batch):
    scores, support, local = net(batch)
    ref = batch['reference']
    truth = batch['truth'].long()
    ids = net.module.address[ref]
    colors = truth.gather(1, ids.flatten(1)).view_as(ids)
    targets = colors[:, :, None].expand_as(local[..., 0])
    ce = F.cross_entropy(local.flatten(0, -2), targets.reshape(-1), reduction='none')
    visible = batch['visibility'].float()
    local_loss = (ce.view_as(visible) * visible).sum() / visible.sum().clamp_min(1)
    # Train intermediate memory states, excluding slots that received no write.
    expected = truth[:, None].expand_as(support)
    loss = F.cross_entropy(scores.flatten(0, -2), expected.flatten(), reduction='none')
    observed = support.detach() > 0
    state_loss = (loss.view_as(support) * observed).sum() / observed.sum().clamp_min(1)
    return state_loss + .65 * local_loss


def load(folder, split, rank):
    return torch.load(folder / f'{split}-{rank}.pt', map_location='cuda', weights_only=True)


def slice_batch(bank, ids):
    return {key: value[ids] for key, value in bank.items()}


@torch.no_grad()
def evaluate(model, bank, detailed=False):
    model.eval()
    obs = model.observe(bank)
    actual = bank['truth']
    reference = bank['reference']
    coverage = F.one_hot(model.front[reference], 6).sum(1).gt(0).all(1)
    variants = ['combined', 'oracle', 'qwen'] if detailed else ['combined']
    stats = {}
    exported = {}
    for mode in variants:
        path = model.estimate(bank, obs[-1], mode)
        final, support = model.read_memory(model.update_memory(obs, path)[:, -1])
        seen = support > 0
        exported[mode] = dict(scores=final.cpu(), support=support.cpu(), path=path.cpu())
        avg = model.accumulate(obs[-1], path)[:, -1]
        correct = (final.argmax(-1) == actual) & seen
        exact = correct.all(1)
        baseline = ((avg.argmax(-1) == actual) & seen).all(1)
        counts = torch.stack([actual.new_tensor(len(actual), dtype=torch.long), coverage.sum(),
                              (path == reference).sum(), seen.all(1).sum(), seen.sum(), correct.sum(),
                              exact.sum(), (exact & coverage).sum(), baseline.sum()])
        dist.all_reduce(counts)
        n, full, poses, written, total, hits, solved, covered, mean = counts.tolist()
        stats[mode] = dict(clips=n, true_six_faces=full, pose=poses/(n*path.size(1)),
                           predicted_six_faces=written, written_cell_accuracy=hits/max(1, total),
                           raw_exact=solved, raw_exact_with_full_coverage=covered, mean_exact=mean)
    return stats, exported


def run(args):
    rank = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    if world != 8:
        raise ValueError('Eight processes must match the eight cache shards')
    torch.cuda.set_device(rank)
    torch.manual_seed(319008 + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    dist.init_process_group('nccl')
    args.out.mkdir(parents=True, exist_ok=True)
    train = load(args.cache, 'train', rank)
    val = load(args.cache, 'val_guided', rank)
    model = CubeMemory().cuda()
    if args.initial:
        model.load_state_dict(torch.load(args.initial, weights_only=True, map_location='cpu'))
        model.structure = PieceContext().cuda()
    net = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False)
    groups = [dict(params=list(net.parameters()))]
    rates = [.002]
    if args.initial:
        groups = [dict(params=[p for name, p in model.named_parameters() if not name.startswith('structure.')]),
                  dict(params=list(model.structure.parameters()))]
        rates = [.00035, .0015]
    optimizer = torch.optim.AdamW(groups, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rates, args.steps, pct_start=.08)
    start = time.monotonic()
    best = -1
    if rank == 0:
        print('world', world, 'global batch', world*args.batch, 'train clips', len(train['truth'])*world,
              'parameters', sum(x.numel() for x in model.parameters()), flush=True)
    for step in range(1, args.steps + 1):
        net.train()
        ids = torch.randint(len(train['truth']), (args.batch,), device='cuda')
        batch = slice_batch(train, ids)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = objective(net, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if rank == 0 and (step <= 2 or step % 100 == 0):
            print(step, 'loss', round(loss.item(), 5), 'seconds', round(time.monotonic()-start, 1), flush=True)
        if step in (50, args.steps) or step % 200 == 0:
            metrics, _ = evaluate(model, val)
            record = metrics['combined']
            score = record['raw_exact'] + record['written_cell_accuracy']
            if rank == 0:
                print('validation', step, record, flush=True)
                if score > best:
                    best = score
                    selected = dict(step=step, validation=record)
                    torch.save(model.state_dict(), args.out / 'next.pt')
                    (args.out / 'next.pt').replace(args.out / 'memory54.pt')
                    (args.out / 'selected.json').write_text(json.dumps(selected, indent=2))
    dist.barrier(device_ids=[rank])
    model.load_state_dict(torch.load(args.out / 'memory54.pt', map_location='cpu', weights_only=True))
    results = {}
    for split in ('val_random', 'test_guided', 'test_random'):
        bank = load(args.cache, split, rank)
        stats, predictions = evaluate(model, bank, detailed=True)
        results[split] = stats
        torch.save(dict(truth=bank['truth'].cpu(), reference=bank['reference'].cpu(), predictions=predictions),
                   args.cache / f'result-{split}-{rank}.pt')
        if rank == 0:
            print(split, stats, flush=True)
    dist.barrier(device_ids=[rank])
    if rank == 0:
        selected.update(steps=args.steps, world=world, batch=args.batch*world, training_clips=len(train['truth'])*world,
                        results=results)
        (args.out / 'metrics.json').write_text(json.dumps(selected, indent=2)+'\n')
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--initial', type=Path)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--batch', type=int, default=64)
    run(parser.parse_args())
