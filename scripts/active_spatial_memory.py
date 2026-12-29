"""Consume only observations. Request centers in order of missing or weak evidence."""
import argparse
import json
import os
from pathlib import Path

import torch
from torch import distributed as dist
from train_spatial_alignment import Align, align_scan, frozen
from train_spatial_memory import load
from eval_spatial_memory import evaluate

CAUTIOUS = dict(min_gap=10., max_penalty=12.)
ADAPTIVE = dict(min_gap=2.5, correction_gap=10., max_penalty=12.)


class ActiveMemory:
    def __init__(self, weights, alignment, device="cuda"):
        self.net = frozen(weights, device)
        self.align = Align().to(device).eval()
        self.align.load_state_dict(torch.load(alignment, weights_only=True, map_location='cpu'))

    @torch.no_grad()
    def scan(self, batch, previous=None):
        if 'reference' in batch or 'truth' in batch:
            raise ValueError('Scan expects observations only')
        return align_scan(self.net, self.align, batch, previous)[:3]

    @staticmethod
    def request(state, scores):
        weight = state[..., -1]
        votes = state[..., -7:-1] / weight.clamp_min(1e-5).unsqueeze(-1)
        agreement = (votes * scores.softmax(-1)).sum(-1)
        risk = 1 - agreement + .45 / (weight+.2)
        risk = risk.unflatten(1, (6, 9))
        priority = risk.mean(-1) + risk.amax(-1) + 10*(weight.unflatten(1, (6, 9)).sum(-1)==0)
        return priority.argsort(-1, descending=True)


def run(args):
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    model = ActiveMemory(args.weights, args.out/'align.pt')
    bank = load(args.cache, 'fresh_random', rank)
    results = {}
    for name, policy in [('original', {}), ('cautious', CAUTIOUS), ('adaptive', ADAPTIVE)]:
        results[name] = evaluate(model, bank, rank, len(bank['truth'])//4, policy)
    if rank == 0:
        (args.out/'aligned_replay.json').write_text(json.dumps(results, indent=2)+'\n')
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('cache','weights','out'):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
