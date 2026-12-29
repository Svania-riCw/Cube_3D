"""Closed-loop simulation with variable turn speed and no keyframe timestamps."""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import distributed as dist

from active_spatial_memory import ActiveMemory, ADAPTIVE
from cube_cadence import Cadence, select_frames
from cube_model import apply_moves, SOLVED_STATE
from cube_vlm_data import sample, ORDER
from eval_spatial_memory import decide


class Operator:
    """Only the operator knows pose. A prompt asks for a center color, never a true pose."""
    def __init__(self, camera):
        self.camera = camera
        matrices = camera.poses.cpu().numpy()
        dest = matrices[camera.trans[0].cpu().numpy()]
        self.rotvec = Rotation.from_matrix(dest @ matrices[0].T).as_rotvec()

    def walk(self, start, requests):
        cam = self.camera
        b = len(start)
        pos = [start]
        actions = []
        for step in range(15):
            p = pos[-1]
            a = torch.randint(1, 7, (b,), device=p.device)
            # Two color prompts per window, with up to two turns to reach each.
            # For an opposite face, first select a random adjacent face.
            if requests is not None and step in (0, 1, 7, 8):
                goal = requests[:, step//7]
                match = cam.front[cam.trans[p, 1:5]] == goal[:, None]
                toward = match.long().argmax(-1)+1
                opposite = (cam.front[p]!=goal) & ~match.any(-1)
                a = torch.where(match.any(-1), toward, a)
                a = torch.where(opposite, (a-1)%4+1, a)
            actions.append(a)
            pos.append(cam.trans[p,a])
        return torch.stack(pos, 1), torch.stack(actions, 1)

    def render(self, atlas, poses, actions, rng):
        # Each 90 degree turn takes 3 to 7 frames. A different random easing
        # curve per turn changes when the halfway orientation is reached.
        b = len(poses)
        durations = np.stack([rng.permutation(np.tile(np.arange(3, 8), 3)) for _ in range(b)])
        end = durations.cumsum(1)
        times = np.arange(75)[None, :]
        step = (times[:, :, None] >= end[:, None, :]).sum(-1)
        row = np.arange(b)[:, None]
        phase = 1 + (times-end[row, step])/durations[row, step]
        phase += rng.uniform(-.13, .13, (b, 15))[row, step]*np.sin(phase*np.pi)
        vec = self.rotvec[actions.cpu().numpy()[row, step]] * phase[:, :, None]
        rot = Rotation.from_rotvec(vec.reshape(-1, 3)).as_matrix().reshape(b, -1, 3, 3)
        rot = torch.tensor(rot, dtype=torch.float32, device=atlas.device)
        base = self.camera.poses[poses]
        orient = rot @ base[torch.arange(b, device=atlas.device)[:, None],
                            torch.as_tensor(step, device=atlas.device)]
        return self.camera.render(atlas, torch.cat((orient, base[:, -1:]), 1), hard=1.)


def scan_video(extractor, cadence, memory, video, previous, baseline=None):
    # The scanner only sees the pixels in this window and its past state.
    score = torch.cat([cadence(x) for x in video.flatten(0, 1).split(256)])
    score = score.view(len(video), -1).cpu().numpy()
    groups = {}
    lengths = []
    for i, row in enumerate(score):
        indices = select_frames(row)[:31]
        lengths.append((len(indices)+1)//2)
        if len(indices) >= 3:
            groups.setdefault(len(indices), []).append((i, indices))
    state = video.new_zeros(len(video), 54, 71) if previous is None else previous.clone()
    for rows in groups.values():
        ids, times = zip(*rows)
        ids = torch.as_tensor(ids, device=video.device)
        times = torch.as_tensor(times, device=video.device)
        obs = extractor(video[ids[:, None], times])
        state[ids] = memory.scan(obs, state[ids])[0]
        if baseline is not None:
            baseline[ids] = memory.net.scan(obs, baseline[ids])[0]
    scores, support = memory.net.read_memory(state)
    return state, scores, support, lengths


def check(scores, support, truth, decisions, visit, policy):
    for i, (s, w) in enumerate(zip(scores.cpu().numpy(), support.cpu().numpy())):
        if i in decisions:
            continue
        result = decide(s, w, **policy)
        if result is None:
            continue
        candidate, moves = result
        original = truth[i]
        hit = candidate == original and apply_moves(original, moves)==SOLVED_STATE
        decisions[i] = (visit, hit)


@torch.inference_mode()
def run(args):
    from spatial_memory_data import Observations, load_frozen
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    assert dist.get_world_size()==8 and args.count % (args.batch*8)==0
    cv2.setNumThreads(1)
    torch.manual_seed(8238)
    args.out.mkdir(parents=True, exist_ok=True)
    extractor = Observations(args.base, args.weights)
    operator = Operator(extractor.camera)
    cadence = load_frozen(Cadence(), args.weights/'temporal/cadence.pt')
    model = ActiveMemory(args.weights/'spatial54/structured.pt', args.alignment)
    totals = torch.zeros(3 if args.compare else 2, args.windows, 9, dtype=torch.long, device='cuda')
    start = time.monotonic()
    failures = []
    # Keep a restartable checkpoint for each worker on shared storage.
    run_id = f'{args.seed}-{args.count}-{args.batch}-{args.windows}-{int(args.compare)}'
    resume = args.out/f'progress-{run_id}-{rank}.json'
    offset = 0
    if args.resume and resume.exists():
        saved = json.loads(resume.read_text())
        offset = saved['offset']
        failures = saved['failures']
        totals.copy_(torch.tensor(saved['totals'], device='cuda'))
    for index in range(offset, args.count, args.batch*8):
        seeds = [args.seed+index+rank+8*i for i in range(args.batch)]
        samples = [sample(seed, test=True) for seed in seeds]
        truth = [''.join(ORDER[c] for c in row[1].flatten()) for row in samples]
        atlas = torch.tensor(np.stack([row[0] for row in samples]), device='cuda')
        atlas = atlas.permute(0, 4, 1, 2, 3).reshape(-1, 3, 576, 96).float()
        labels = torch.tensor(np.stack([row[1] for row in samples]), device='cuda').view(-1, 54)
        for assisted in (0, 1):
            # Identical initial state, turn proposals, timing, and rendering noise.
            rng = np.random.default_rng(seeds[0]+5317)
            torch.cuda.manual_seed(seeds[0]+21220)
            p = torch.randint(24, (len(atlas),), device='cuda')
            requests = state = None
            decisions = {}
            old_decisions = {}
            baseline = atlas.new_zeros(len(atlas), 54, 71) if args.compare and not assisted else None
            covered = torch.zeros(len(atlas), 6, dtype=torch.bool, device='cuda')
            for visit in range(args.windows):
                poses, actions = operator.walk(p, requests)
                video = operator.render(atlas, poses, actions, rng)
                p = poses[:, -1]
                state, scores, support, lengths = scan_video(extractor, cadence, model, video, state, baseline)
                covered.scatter_(1, extractor.camera.front[poses], True)
                needs_prompt = ~covered.all(-1)
                requests = model.request(state, scores)[:, :2] if assisted else None
                useful = 0 if not assisted else int((~covered.gather(1, requests)).any(-1).sum())
                cases = [(assisted, scores, support, decisions, ADAPTIVE)]
                if baseline is not None:
                    cases.append((2, *model.net.read_memory(baseline), old_decisions, {}))
                for method, logits, evidence, accepted, policy in cases:
                    check(logits, evidence, truth, accepted, visit, policy)
                    correct = sum(hit for _, hit in accepted.values())
                    raw = int(((logits.argmax(-1)==labels) & (evidence>0)).all(1).sum())
                    counts = [len(atlas), correct, len(accepted)-correct, len(atlas)-len(accepted),
                              int(covered.all(-1).sum()), sum(lengths), int(needs_prompt.sum()), useful, raw]
                    totals[method, visit] += torch.tensor(counts, device='cuda')
            for method, _, _, accepted, _ in cases:
                for i, seed in enumerate(seeds):
                    if i not in accepted or not accepted[i][1]:
                        failures.append(dict(seed=seed, method=('random','prompted','baseline')[method],
                                             wrong_at=accepted[i][0]+1 if i in accepted else None))
        progress = dict(offset=index+args.batch*8, totals=totals.tolist(), failures=failures)
        resume.with_suffix('.tmp').write_text(json.dumps(progress)+'\n')
        resume.with_suffix('.tmp').replace(resume)
        print('rank', rank, 'completed', progress['offset']//8, 'cubes',
              round(time.monotonic()-start,1), 'seconds', flush=True)
    dist.all_reduce(totals)
    all_failures = [None]*8
    dist.all_gather_object(all_failures, failures)
    if rank == 0:
        results = dict(seed=args.seed, count=args.count, batch=args.batch, frames_per_window=76,
                       turns_per_window=15, policy=ADAPTIVE, failures=sum(all_failures, []))
        for name, bank in zip(('random','prompted','baseline'), totals.tolist()):
            rows = []
            for v, (n, good, bad, pending, covered, peaks, missing, useful, raw) in enumerate(bank):
                rows.append(dict(windows=v+1, correct=good, wrong=bad, rescan=pending, raw_exact=raw,
                                 six_faces_shown=covered, mean_detected_views=peaks/n,
                                 incomplete_coverage=missing, requested_missing=useful if name=='prompted' else None))
            results[name] = rows
            print(name, rows, flush=True)
        (args.out/f'spin-{args.seed}.json').write_text(json.dumps(results, indent=2)+'\n')
    dist.destroy_process_group()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('base','weights','alignment','out'):
        p.add_argument(name, type=Path)
    p.add_argument('--compare', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--count', type=int, default=512)
    p.add_argument('--seed', type=int, default=101000000)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--windows', type=int, default=4)
    run(p.parse_args())
