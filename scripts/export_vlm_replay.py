"""Record an actual two-window CPU inference for the exhibit. No camera footage."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from active_spatial_memory import ADAPTIVE
from cube_cadence import select_frames
from cube_model import SOLVED_STATE, apply_moves
from cube_vlm_data import sample, ORDER
from eval_active_spin import Operator
from eval_spatial_memory import decide
from spatial_cpu import SpatialReader
from temporal_reconstruction import FACE, ROT
from train_spatial_alignment import align_scan


@torch.inference_mode()
def capture(reader, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 5317)
    atlas, labels, _ = sample(seed, test=True)
    atlas = torch.tensor(atlas).permute(3, 0, 1, 2).reshape(1, 3, 576, 96).float()
    operator = Operator(reader.extractor.camera)
    pose = torch.randint(24, (1,))
    previous = requests = None
    frames, history = [], []
    model = reader.memory
    for window in range(2):
        poses, actions = operator.walk(pose, requests)
        video = operator.render(atlas, poses, actions, rng)[0].round().clamp(0, 255)
        pose = poses[:, -1]
        key = select_frames(reader.cadence(video).numpy())[:31]
        if len(key) < 3:
            return
        obs = reader.extractor(video[None, key])
        state, logits, support, path, confidence = align_scan(model.net, model.align, obs, previous)
        # Reproduce the intermediate writes of the same bidirectional window.
        h, local, quality, avg = model.net.observe(obs)
        weighted = h, local, quality * confidence[..., None, None, None].square(), avg
        memory = model.net.update_memory(weighted, path, previous)
        torch.testing.assert_close(memory[:, -1], state)
        scores, weights = model.net.read_memory(memory[0])
        prob, best = scores.softmax(-1).max(-1)
        for j, (t, p) in enumerate(zip(key[::2], path[0].tolist())):
            board = ''.join(ORDER[c] if w > 0 and q > .8 else '?'
                            for c, w, q in zip(best[j], weights[j], prob[j]))
            history.append(dict(t=int(t)+len(frames), face=int(FACE[p]), roll=int(ROT[p]),
                                board=board, confidence=round(float(confidence[0,j]),3),
                                focus=int(model.request(memory[:,j],scores[j:j+1])[0,0])))
        for frame in video.permute(0, 2, 3, 1).byte().numpy():
            frames.append('data:image/png;base64,' + base64.b64encode(
                cv2.imencode('.png', frame[:,:,::-1])[1]).decode())
        requests = model.request(state, logits)[:, :2]
        proposal = decide(logits[0].numpy(),support[0].numpy(),**ADAPTIVE)
        if window == 0:
            if proposal or not 27 <= 54-board.count('?') <= 45:
                return
            first_focus = int(requests[0,0])
            previous = state
    truth = ''.join(ORDER[c] for c in labels.flat)
    if proposal and proposal[0]==truth and apply_moves(truth,proposal[1])==SOLVED_STATE:
        return dict(seed=seed, frames=frames, history=history, prompt=first_focus,
                    split=76, state=proposal[0], moves=proposal[1])


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--start',type=int,default=731000000)
    parser.add_argument('--output',type=Path,default=Path('continuum/vlm_replay.json'))
    args=parser.parse_args()
    reader=SpatialReader()
    for seed in range(args.start, args.start+32):
        print('Trying',seed,flush=True)
        record=capture(reader,seed)
        if record:
            args.output.write_text(json.dumps(record,separators=(',',':'))+'\n')
            print(seed,len(record['history']),len(record['moves']),record['prompt'])
            break
    else:
        raise RuntimeError('No verified two-window example found')
