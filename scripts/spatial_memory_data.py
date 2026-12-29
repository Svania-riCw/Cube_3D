"""Render fixed-state clips and cache pixel-only observations for the 54-slot memory."""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from temporal_cube import Camera, VideoPose, smooth_path
from train_view_track import ViewTrack
from train_view_transformer import ViewTransformer


def load_frozen(model, path, device='cuda'):
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return model.to(device).eval().requires_grad_(False)


def sample_stickers(images, corners):
    """Bilinearly sample the interior of each sticker from four predicted corners."""
    offsets = torch.linspace(-.30, .30, 5, device=images.device)
    coords = (torch.arange(3, device=images.device)[:, None] + .5 + offsets) / 3
    v, u = torch.meshgrid(coords.flatten(), coords.flatten(), indexing='ij')
    weights = torch.stack(((1-u)*(1-v), u*(1-v), u*v, (1-u)*v), dim=-1)
    grid = (weights.view(225, 4) @ corners).view(-1, 15, 15, 2)
    patches = F.grid_sample(images.float(), grid, align_corners=True)
    patches = patches.reshape(-1, 3, 3, 5, 3, 5).permute(0, 2, 4, 3, 5, 1)
    return patches.reshape(-1, 9, 25, 3).round().clamp(0, 255).byte()


class Observations:
    def __init__(self, base, weights, device='cuda'):
        self.camera = Camera(device)
        if device == 'cpu':
            from spatial_cpu import VisionReader
            self.reader = VisionReader(base)
            self.visual = self.reader.visual
        else:
            from cube_vlm import Reader
            self.reader = Reader(base).to(device).eval()
            self.visual = self.reader.backbone.get_base_model().visual
        self.views = load_frozen(ViewTransformer(5120), weights / 'handheld/views.pt', device)
        self.motion = load_frozen(VideoPose(), weights / 'temporal/pose.pt', device)
        self.tracker = load_frozen(ViewTrack(), weights / 'temporal/tracker.pt', device)
        self.inverse = torch.tensor([0, 2, 1, 4, 3, 6, 5], device=device)

    @torch.inference_mode()
    def __call__(self, video):
        batch, frames = video.shape[:2]
        steps = (frames + 1) // 2
        pixels = video.flatten(0, 1).permute(0, 2, 3, 1).round().byte()
        merged, stack = self.visual(self.reader.patchify(pixels).to(self.visual.dtype),
                               grid_thw=self.reader.grid.repeat(len(pixels), 1))
        tokens = torch.cat((stack[0], merged), -1).reshape(batch, frames, 9, -1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=video.is_cuda):
            pose, action, _ = self.views(tokens)
            code = self.views.view(self.views.patch(tokens[:, ::2]).flatten(2))
            motion, turns, _ = self.motion(video)
        # Both pose models use only video. The geometry tracker sees an estimated
        # relative turn, including for the oracle-addressing evaluation.
        _, move = smooth_path(motion, turns, self.camera.trans)
        relative = move.new_zeros(batch, steps, 3)
        relative[:, 1:, 0] = self.inverse[move]
        relative[:, :-1, 2] = move
        index = 2 * torch.arange(steps, device=video.device)[:, None] + torch.arange(-1, 2, device=video.device)
        windows = video[:, index.clamp(0, frames - 1)].flatten(0, 1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=video.is_cuda):
            corners, visible = self.tracker(windows, relative.flatten(0, 1))
        rgb = sample_stickers(windows.flatten(0, 1), corners.flatten(0, 1))
        visible = visible.view(batch, steps, 3, 9).sigmoid()
        visible[:, 0, 0] = visible[:, -1, 2] = 0
        return dict(rgb=rgb.view(batch, steps, 3, 9, 25, 3), visibility=visible.half(),
                    code=code.half(), pose=pose.float(), action=action.float(),
                    motion=motion.float(), turns=turns.float())


def shard(args, extractor, rank, split, name, repeats, seed):
    output = args.cache / f'{name}-{rank}.pt'
    torch.cuda.manual_seed(seed + rank)
    if split == 'fresh':
        from cube_vlm_data import sample
        import cv2
        cv2.setNumThreads(1)
        samples = [sample(99000000 + i, test=True) for i in range(rank, 512, 8)]
        images = np.stack([row[0] for row in samples])
        labels = np.stack([row[1] for row in samples])
        part = slice(None)
    else:
        images = np.load(args.data / (split + '.npy'), mmap_mode='r')
        labels = np.load(args.data / (split + '-labels.npy'), mmap_mode='r')
        part = slice(rank // 4, None, 2) if split.startswith('train') else slice(rank, None, 8)
    atlas = torch.tensor(np.array(images[part]), device='cuda').permute(0, 4, 1, 2, 3)
    atlas = atlas.reshape(len(atlas), 3, 576, 96)
    target = torch.tensor(np.array(labels[part]), device='cuda').reshape(-1, 54)
    chunks = []
    start = time.monotonic()
    for repeat in range(repeats):
        for i in range(0, len(atlas), args.batch):
            guided = (i // args.batch + repeat) % 2 == 1 if name == 'train' else name.endswith('guided')
            video, poses, _ = extractor.camera.make(atlas[i:i+args.batch].float(), 16, hard=1.,
                                                     prefer_unseen=guided)
            row = extractor(video)
            row.update(truth=target[i:i+len(video)], reference=poses)
            chunks.append(row)
            if len(chunks) % 24 == 0:
                torch.cuda.synchronize()
                print(rank, name, len(chunks), 'batches', round(time.monotonic() - start, 2), flush=True)
    packed = {key: torch.cat([row[key] for row in chunks]).cpu() for key in chunks[0]}
    torch.save(packed, output.with_suffix('.tmp'))
    output.with_suffix('.tmp').replace(output)
    print(rank, name, 'saved', len(packed['truth']), 'clips', round(time.monotonic() - start, 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('base', 'weights', 'data', 'cache'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--fresh', action='store_true')
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != 8:
        raise ValueError('Expected eight workers')
    torch.cuda.set_device(rank)
    torch.manual_seed(4185)
    torch.backends.cuda.matmul.allow_tf32 = True
    args.cache.mkdir(parents=True, exist_ok=True)
    extractor = Observations(args.base, args.weights)
    splits = [
            ('val', 'val_guided', 4, 52670), ('val', 'val_random', 4, 48219),
            ('train' + str(rank % 4), 'train', 1, 972011),
            ('test', 'test_guided', 4, 612691), ('test', 'test_random', 4, 923740)]
    if args.fresh:
        splits = [('fresh', 'fresh_guided', 4, 415710), ('fresh', 'fresh_random', 4, 751300)]
    for split, name, repeats, seed in splits:
        shard(args, extractor, rank, split, name, repeats, seed)
