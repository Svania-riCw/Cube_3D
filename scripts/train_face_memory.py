"""Fuse rotated, partially visible Qwen face observations into a six-face memory."""
import argparse
import json
import os
from pathlib import Path

import torch
from torch import distributed as dist, nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from cube_vlm import Reader, data


def rotations(x):
    """Four equally valid image-plane orientations, keeping the sticker features."""
    grid = x.unflatten(-2, (3, 3))
    return torch.stack([grid.rot90(k, (-3, -2)).flatten(-3, -2) for k in range(4)], -3)


def align(features):
    # Choose the view with most agreement with other views as a local reference.
    variants = rotations(features)
    probs = variants[..., :6]
    pairs = torch.einsum('bisc,bjrsc->bijr', features[..., :6], probs)
    support, turns = pairs.max(-1)
    anchor = support.sum(-1).argmax(-1)
    batch = torch.arange(len(features), device=features.device)
    best = turns[batch, anchor]
    aligned = variants[batch[:, None], torch.arange(features.size(1), device=features.device), best]
    return aligned, anchor


class FaceMemory(nn.Module):
    """Attention across visits to each sticker, with no dependence on scan order."""
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(21, 48)
        self.temporal = nn.TransformerEncoderLayer(
            48, 4, dim_feedforward=96, dropout=0., batch_first=True, norm_first=True)
        self.vote = nn.Linear(48, 6)

    def forward(self, aligned):
        # Mean agreement over the other stickers helps reject an entire bad crop.
        probs = aligned[..., :6]
        mean = probs.mean(1, keepdim=True)
        similarity = (probs * mean).sum(-1, keepdim=True)
        context = similarity.mean(2, keepdim=True).expand_as(similarity)
        tokens = self.project(torch.cat([aligned, similarity, context], dim=-1))
        tokens = tokens.transpose(1, 2).flatten(0, 1)
        pooled = self.temporal(tokens).mean(1)
        residual = self.vote(pooled).reshape(len(aligned), 9, 6)
        return mean.squeeze(1).clamp_min(1e-5).log() + residual


@torch.no_grad()
def describe(reader, frames):
    logits = reader(frames).float()
    patches = frames.view(-1, 3, 32, 3, 32, 3).transpose(2, 3)
    pixels = patches[:, :, :, 6:26, 6:26].reshape(-1, 9, 400, 3).float() / 255
    # Include absolute confidence and colour statistics to distinguish skin and glare.
    confidence = logits.topk(2, -1).values
    margin = (confidence[..., :1] - confidence[..., 1:]) / 10
    return torch.cat([logits.softmax(-1), (logits - logits.mean(-1, True)) / 10,
                      pixels.mean(2), pixels.std(2), margin], -1)


def augment(faces):
    n = len(faces)
    def rand(*shape):
        return torch.rand(n, *shape, device=faces.device)
    grid = torch.linspace(-1, 1, 96, device=faces.device)
    y, x = torch.meshgrid(grid, grid, indexing='ij')
    xy = torch.stack([x, y], -1)
    shift = (rand(1, 1, 2) - .5) * .24
    warp = xy * (.90 + .20 * rand(1, 1, 2)) + shift
    image = F.grid_sample(faces.permute(0, 3, 1, 2).float(), warp,
                          align_corners=True, padding_mode='border').permute(0, 2, 3, 1)
    image = image * (.70 + .52 * rand(1, 1, 1)) * (.84 + .32 * rand(1, 1, 3))
    # A fingertip extending from the edge, observed at different rolls on each visit.
    d = ((x - 1.8 * rand(1, 1) + .9) * 1.6).square() + (y - .9).square()
    mask = ((rand(1, 1) * .6 - d) * 45).clamp(0, 1) * (rand(1, 1) < .63)
    skin = image.new_tensor([213, 152, 113]) * (.5 + .59 * rand(1, 1, 1))
    image = torch.lerp(image, skin, mask[..., None])
    return image.clamp(0, 255).byte().contiguous()


@torch.no_grad()
def encode(reader, folder, split, rank, world, visits):
    images, labels = data(folder, split)
    # Partition whole cubes. The grouped crops are used to isolate memory quality.
    images = images.view(-1, 6, 96, 96, 3)[rank::world].flatten(0, 1).cuda()
    labels = labels.view(-1, 6, 9)[rank::world].flatten(0, 1).cuda()
    views = []
    for index in range(visits):
        rolled = images.rot90(index % 4, (1, 2))
        chunks = [describe(reader, augment(chunk)) for chunk in rolled.split(96)]
        views.append(torch.cat(chunks))
    return torch.stack(views, 1), labels


def metrics(model, bank, visits):
    x, y = bank
    aligned, _ = align(x[:, :visits])
    labels = rotations(y[..., None]).squeeze(-1)
    totals = []
    for prediction in (x[:, 0, :, :6], aligned[..., :6].mean(1), model(aligned)):
        correct = (prediction.argmax(-1)[:, None] == labels).sum(-1).amax(-1)
        totals.extend([correct.sum(), (correct == 9).sum(), (correct.view(-1, 6) == 9).all(-1).sum()])
    values = torch.stack(totals + [y.new_tensor(len(y))])
    dist.all_reduce(values)
    count = int(values[-1])
    result = dict(cubes=count // 6, views_per_face=visits)
    for name, (cells, faces, cubes) in zip(('single', 'mean', 'memory'), values[:-1].view(3, 3).tolist()):
        result[name] = dict(cell=cells / (9 * count), face=faces / count, six_faces=cubes)
    return result


def train(args):
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    world = dist.get_world_size()
    if world not in (4, 8):
        raise ValueError("Use four or eight workers for the four training shards")
    torch.manual_seed(1736 + rank)
    reader = Reader(args.base, args.adapter).cuda().eval()
    shard = 'train' + str(rank % 4)
    train_x, train_y = encode(reader, args.data, shard, rank // 4, world // 4, 5)
    if rank == 0:
        print('encoded training observations', train_x.shape, flush=True)
    val = encode(reader, args.data, 'val', rank, world, 5)
    model = FaceMemory().cuda()
    net = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, .002, args.steps, pct_start=.08)
    args.out.mkdir(parents=True, exist_ok=True)
    best = -1
    for step in range(1, args.steps + 1):
        net.train()
        idx = torch.randint(len(train_x), (128,), device='cuda')
        visits = 2 + step % 4
        order = torch.rand(128, 5, device='cuda').argsort(1)[:, :visits]
        observations = train_x[idx[:, None], order]
        aligned, anchor = align(observations)
        # Only the loss sees the true orientation of the chosen reference.
        turn = order.gather(1, anchor[:, None]).squeeze(1) % 4
        target = rotations(train_y[idx, :, None])[torch.arange(len(idx), device='cuda'), turn, :, 0]
        logits = net(aligned)
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        schedule.step()
        if step % 200 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                report = metrics(model, val, 4)
            score = report['memory']['face'] + report['memory']['cell']
            if rank == 0:
                print(step, float(loss), report, flush=True)
                if score > best:
                    best = score
                    torch.save(model.state_dict(), args.out / 'next.pt')
                    (args.out / 'next.pt').replace(args.out / 'memory.pt')
                    selected = dict(step=step, validation=report)
    dist.barrier()
    model.load_state_dict(torch.load(args.out / 'memory.pt', weights_only=True, map_location='cpu'))
    torch.cuda.manual_seed(70236 + rank)
    test = encode(reader, args.data, 'test', rank, world, 5)
    with torch.no_grad():
        results = [metrics(model, test, k) for k in (2, 3, 4, 5)]
    if rank == 0:
        selected.update(steps=args.steps, world=world, test=results)
        print(json.dumps(selected), flush=True)
        (args.out / 'memory.json').write_text(json.dumps(selected, indent=2) + '\n')
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('base', 'adapter', 'data', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--steps', type=int, default=1200)
    train(parser.parse_args())
