"""Run the Qwen visual encoder and the trained spatial heads on CPU, without loading the LLM."""
import json
from pathlib import Path

import numpy as np
import torch

from active_spatial_memory import ActiveMemory, ADAPTIVE
from cube_cadence import Cadence, select_frames
from eval_spatial_memory import decide, ORDER
from spatial_memory_data import Observations, load_frozen


class VisionReader:
    def __init__(self, base):
        from safetensors import safe_open
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionConfig, Qwen3VLVisionModel
        from transformers.modeling_utils import no_init_weights
        cfg = Qwen3VLVisionConfig(**json.loads((base/'config.json').read_text())['vision_config'])
        cfg._attn_implementation = 'sdpa'
        with no_init_weights():
            self.visual = Qwen3VLVisionModel(cfg)
        index = json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
        prefix = 'model.visual.'
        tensors = {}
        for shard in {s for k,s in index.items() if k.startswith(prefix)}:
            with safe_open(base/shard, framework='pt', device='cpu') as f:
                tensors.update({k[len(prefix):]:f.get_tensor(k) for k in f.keys() if k.startswith(prefix)})
        self.visual.load_state_dict(tensors)
        self.visual.eval().requires_grad_(False)
        self.grid = torch.tensor([[1,6,6]])
        self.h = self.w = 3
        config = json.loads((base/'preprocessor_config.json').read_text())
        self.mean = torch.tensor(config['image_mean']).view(1,3,1,1)
        self.std = torch.tensor(config['image_std']).view(1,3,1,1)

    def patchify(self, x):
        x = (x.permute(0,3,1,2).float()/255 - self.mean)/self.std
        return (x.reshape(-1,3,self.h,2,16,self.w,2,16).permute(0,2,5,3,6,1,4,7)
                .unsqueeze(6).expand(-1,-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536))


def camera_indices(evidence):
    """Choose one clear frontal view per visit, leaving room for a motion frame."""
    visits = []
    for i, item in enumerate(evidence):
        if item is None:
            continue
        label, score, _ = item
        if not visits or visits[-1][0]!=label or i-visits[-1][1]>5:
            visits.append([label,i,i,score])
        else:
            visits[-1][1] = i
            if score>visits[-1][3]:
                visits[-1][2:] = [i,score]
    chosen = []
    for _,_,idx,score in visits:
        if chosen and idx-chosen[-1][0]<2:
            if score>chosen[-1][1]:
                chosen[-1] = (idx,score)
            continue
        chosen.append((idx,score))
    selected = []
    for idx,_ in chosen[:16]:
        if selected:
            selected.append((selected[-1]+idx)//2)
        selected.append(idx)
    return selected


def rectify(obs, evidence, selected):
    """Replace the frontal sticker samples only, keeping predicted adjacent views."""
    from fuse_cube_video import calibrated_cells
    for step, idx in enumerate(selected[::2]):
        if evidence[idx] is None:
            continue
        _, _, patch = evidence[idx]
        cells = patch.reshape(3,32,3,32,3).transpose(0,2,1,3,4).reshape(9,32,32,3)
        obs['rgb'][0,step,1] = torch.from_numpy(cells[:,6:27:5,6:27:5].reshape(9,25,3))
        obs['visibility'][0,step,1] = torch.from_numpy(calibrated_cells(patch[None])[0].max(1).clip(0,1))


class SpatialReader:
    def __init__(self):
        torch.set_num_threads(3)
        root = Path(__file__).resolve().parents[1]
        weights = root/'models/cube_vlm'
        self.extractor = Observations(root/'.cube-local/cv3/qwen', weights, 'cpu')
        self.cadence = load_frozen(Cadence(), weights/'temporal/cadence.pt', 'cpu')
        self.memory = ActiveMemory(weights/'spatial54/structured.pt', weights/'spatial54/align.pt', 'cpu')

    @torch.inference_mode()
    def encode(self, frames, evidence=None):
        pixels = torch.from_numpy(np.stack(frames)).permute(0,3,1,2)
        phases = self.cadence(pixels).numpy()
        selected = select_frames(phases)[:31]
        if evidence is not None:
            anchors = camera_indices(evidence)
            if len(anchors)>=3 and (len(selected)<7 or len(anchors)>=len(selected)):
                selected = anchors
        if len(selected) < 3:
            return None, 0
        obs = self.extractor(pixels[None, selected].float())
        if evidence is not None:
            rectify(obs, evidence, selected)
        return obs, (len(selected)+1)//2

    @torch.inference_mode()
    def analyze(self, frames, previous, evidence=None):
        obs, views = self.encode(frames, evidence)
        if obs is None:
            return previous, None
        state, scores, support = self.memory.scan(obs, previous)
        priority = self.memory.request(state, scores)[0].tolist()
        candidate = decide(scores[0].numpy(), support[0].numpy(), **ADAPTIVE)
        prob, colors = scores[0].softmax(-1).max(-1)
        board = ''.join(ORDER[c] if p>.8 and w>0 else '?' for c,p,w in zip(colors,prob,support[0]))
        return state, dict(order=''.join(ORDER[i] for i in priority), views=views,
                           board=board, proposal=candidate)
