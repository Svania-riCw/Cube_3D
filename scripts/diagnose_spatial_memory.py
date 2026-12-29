"""Trace the first wrong acceptance and any unfinished scans on a cached replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from train_spatial_memory import CubeMemory, load, slice_batch
from eval_spatial_memory import decide, ORDER, decode


@torch.inference_mode()
def run(args):
    net = CubeMemory(structured=True).cuda().eval()
    net.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True))
    rows = []
    for rank in range(8):
        bank = load(args.cache, 'fresh_random', rank)
        n = len(bank['truth']) // 4
        memory = oracle = None
        closed = set()
        paths, refs = [], []
        for v in range(4):
            part = slice_batch(bank, slice(v*n, (v+1)*n))
            truth = part.pop('truth')
            ref = part.pop('reference')
            obs = net.observe(part)
            pose = net.estimate(part, obs[-1], 'combined')
            paths.append(pose)
            refs.append(ref)
            memory = net.update_memory(obs, pose, memory)[:, -1]
            oracle = net.update_memory(obs, ref, oracle)[:, -1]
            scores, support = net.read_memory(memory)
            ideal, weights = net.read_memory(oracle)
            for i, (s, w) in enumerate(zip(scores.cpu().numpy(), support.cpu().numpy())):
                if i in closed:
                    continue
                proposal = decide(s, w)
                if proposal is None and v < 3:
                    continue
                closed.add(i)
                target = ''.join(ORDER[x] for x in truth[i].tolist())
                if proposal and proposal[0] == target:
                    continue
                p, t = (torch.cat(a, 1)[i] for a in (paths, refs))
                alt = decide(ideal[i].cpu().numpy(), weights[i].cpu().numpy())
                scaled = np.maximum(s-s.max(1, keepdims=True), -6.) * np.clip(w[:, None]**.5, .15, 1.5)
                scaled[4::9] = np.eye(6)*10
                state, corrections, gap = decode(scaled, with_margin=True)
                row = dict(seed=99000000+8*i+rank, clips=v+1, wrong=bool(proposal),
                           visits=torch.bincount(net.front[t], minlength=6).tolist(),
                           pose_errors=int((p!=t).sum()), face_errors=int((net.front[p]!=net.front[t]).sum()),
                           raw_errors=(s.argmax(1)!=truth[i].cpu().numpy()).nonzero()[0].tolist(),
                           changes=corrections, gap=gap, weak=float(w.min()),
                           mistakes=[j for j in range(54) if target[j]!=state[j]],
                           oracle_pass=bool(alt and alt[0]==target))
                print(row, flush=True)
                rows.append(row)
    args.out.write_text(json.dumps(rows, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for k in ('cache','weights','out'):
        parser.add_argument(k, type=Path)
    run(parser.parse_args())
