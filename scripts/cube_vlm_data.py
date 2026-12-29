"""Generate labelled, physically reachable six-view cubes. Keep test palette 4 unseen."""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.append(str(ROOT / '.cube-local/packages'))
from cube_model import SOLVED_STATE, apply_moves

ORDER = 'URFDLB'
SIZE = 96


def sample(seed, test=False, size=SIZE):
    from train_neural_color_net import render_synthetic_warped_face
    rng = random.Random(seed)
    nr = np.random.default_rng(seed)
    moves = []
    for _ in range(20):
        choices = ORDER if not moves else ORDER.replace(moves[-1][0], '')
        moves.append(rng.choice(choices) + rng.choice(['', "'", '2']))
    state = apply_moves(SOLVED_STATE, moves)
    y = np.array([ORDER.index(c) for c in state], np.uint8).reshape(6, 9)
    palette = 4 if test else rng.randrange(4)
    images = []
    for labels in y:
        image, _ = render_synthetic_warped_face(rng, nr, labels.tolist(), palette_idx=palette)
        images.append(cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    return np.stack(images), y, moves


def build(folder, name, start, count, size):
    if (folder / (name + '.done')).exists():
        return
    x = np.lib.format.open_memmap(folder / (name + '.npy'), mode='w+', dtype='uint8',
                                  shape=(count, 6, size, size, 3))
    y = np.empty((count, 6, 9), np.uint8)
    with (folder / (name + '.jsonl')).open('w') as f:
        for i in range(count):
            x[i], y[i], moves = sample(i + start, name == 'test', size)
            print(json.dumps({'seed': i + start, 'scramble': moves}), file=f)
            if i % 256 == 0:
                print(name, i, count, flush=True)
    x.flush()
    np.save(folder / (name + '-labels.npy'), y)
    (folder / (name + '.done')).touch()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--count', type=int, default=4608)
    p.add_argument('--size', type=int, choices=(96,192), default=96)
    args = p.parse_args()
    cv2.setNumThreads(1)
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.shard == 0:
        build(args.folder, 'test', 90000000, 256, args.size)
        build(args.folder, 'val', 80000000, 64, args.size)
    build(args.folder, 'train%d' % args.shard, 314159 + (1000000 if args.size==192 else 0) + args.shard * 100000, args.count, args.size)
