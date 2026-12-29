"""Replay up to four independent spins of the same hidden scramble with persistent state."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist

from cube_model import apply_moves, SOLVED_STATE, validate_and_solve
from train_spatial_memory import CubeMemory, load, slice_batch
from vlm_cube_decode import ORDER, decode


def decide(logits, support, min_gap=2.5, max_penalty=19, correction_gap=None):
    if np.any(support <= 0):
        return None
    # Keep a weak or occluded view from overwhelming the physical constraints.
    scores = logits - logits.max(-1, keepdims=True)
    scores = np.maximum(scores, -6.) * np.clip(support[:, None] ** .5, .15, 1.5)
    scores[4::9] = np.eye(6) * 10
    state, changed, gap = decode(scores, with_margin=True)
    if correction_gap is not None and changed:
        min_gap = max(min_gap, correction_gap)
    indices = [ORDER.index(c) for c in state]
    penalty = (scores.max(1) - scores[np.arange(54), indices]).sum()
    if gap < min_gap or penalty > max_penalty:
        return None
    result = validate_and_solve(state)
    if not result['ok'] or apply_moves(state, result['moves']) != SOLVED_STATE:
        raise ValueError('Invalid projected state')
    return state, result['moves']


@torch.inference_mode()
def evaluate(model, data, rank, count, policy=None):
    truth = data['truth'][:count].cpu().numpy()
    if not torch.equal(data['truth'], data['truth'][:count].repeat(4, 1)):
        raise ValueError('Revisits must belong to the same hidden state')
    state = None
    accepted = {}
    confirmed = {}
    last = {}
    rows = []
    for visit in range(4):
        part = slice_batch(data, slice(count * visit, count * (visit + 1)))
        observations = {k: v for k, v in part.items() if k not in ('truth', 'reference')}
        state, logits, support = model.scan(observations, previous=state)
        logits, support = logits.cpu().numpy(), support.cpu().numpy()
        complete = (support > 0).all(1)
        raw = (logits.argmax(-1) == truth).all(1) & complete
        for idx in np.flatnonzero(complete):
            if idx in confirmed:
                continue
            proposal = decide(logits[idx], support[idx], **(policy or {}))
            if proposal is None:
                last.pop(idx, None)
                continue
            predicted, moves = proposal
            stable = last.get(idx) == predicted
            last[idx] = predicted
            original = ''.join(ORDER[i] for i in truth[idx])
            hit = bool(predicted == original and apply_moves(original, moves) == SOLVED_STATE)
            accepted.setdefault(idx, hit)
            if stable:
                confirmed[idx] = hit
        totals = torch.tensor([count, complete.sum(), raw.sum(), sum(accepted.values()),
                               len(accepted)-sum(accepted.values()), count-len(accepted),
                               sum(confirmed.values()), len(confirmed)-sum(confirmed.values()),
                               count-len(confirmed)], device='cuda')
        dist.all_reduce(totals)
        row = dict(zip(('cubes', 'written_all', 'raw_exact', 'verified', 'wrong', 'rescan',
                        'confirmed_correct', 'confirmed_wrong', 'confirmed_pending'), totals.tolist()))
        row.update(clips=visit+1, key_views=16*(visit+1))
        if rank == 0:
            print(row, flush=True)
        rows.append(row)
    return rows


@torch.inference_mode()
def independent(model, first, second, rank):
    """Alternate disjoint clips between two memories. Never mix their predictions."""
    count = len(first['truth']) // 4
    truth = first['truth'][:count].cpu().numpy()
    memories = [None, None]
    candidates = [[None] * count for _ in range(2)]
    decisions = {}
    rows = []
    for visit, bank in enumerate((first, first, second, second)):
        side = visit % 2
        part = slice_batch(bank, slice(visit * count, (visit + 1) * count))
        if not torch.equal(first['truth'][:count], part['truth']):
            raise ValueError('Mismatched simulated cube')
        observations = {k: v for k, v in part.items() if k not in ('truth', 'reference')}
        memories[side], scores, support = model.scan(observations, previous=memories[side])
        for idx, (score, weight) in enumerate(zip(scores.cpu().numpy(), support.cpu().numpy())):
            if idx in decisions:
                continue
            proposal = decide(score, weight)
            candidates[side][idx] = proposal[0] if proposal else None
            if proposal is None or candidates[1-side][idx] != proposal[0]:
                continue
            state, moves = proposal
            original = ''.join(ORDER[i] for i in truth[idx])
            decisions[idx] = state == original and apply_moves(original, moves) == SOLVED_STATE
        if visit:
            totals = torch.tensor([count, sum(decisions.values()), len(decisions)-sum(decisions.values()),
                                   count-len(decisions)], device='cuda')
            dist.all_reduce(totals)
            row = dict(zip(('cubes', 'verified', 'wrong', 'rescan'), totals.tolist()))
            row.update(clips=visit+1, key_views=16*(visit+1))
            rows.append(row)
            if rank == 0:
                print(row, flush=True)
    return rows


def run(args):
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    weights = torch.load(args.out / 'memory54.pt', map_location='cpu', weights_only=True)
    model = CubeMemory(structured='structure.neighbors' in weights).cuda().eval()
    model.load_state_dict(weights)
    report = {}
    splits = ('fresh_guided', 'fresh_random') if args.fresh else ('test_guided', 'test_random')
    if args.independent:
        guided, random = [load(args.cache, split, rank) for split in splits]
        for name, first, second in [('random', random, random), ('guided', guided, guided),
                                    ('random_then_guided', random, guided)]:
            report[name] = independent(model, first, second, rank)
    else:
        for split in splits:
            data = load(args.cache, split, rank)
            report[split] = evaluate(model, data, rank, len(data['truth'])//4)
    if rank == 0:
        name = 'fresh54.json' if args.fresh else 'replay54.json'
        if args.independent:
            name = 'independent_' + name
        (args.out / name).write_text(json.dumps(report, indent=2)+'\n')
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--fresh', action='store_true')
    parser.add_argument('--independent', action='store_true')
    run(parser.parse_args())
