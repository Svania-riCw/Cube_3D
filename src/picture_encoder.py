"""DINOv2 boundary matching with a 26-node physical cubie graph."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from supercube_model import CENTER_SLOTS, EDGE_SLOTS, CORNER_SLOTS

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / '.cube-local/dino'
ADAPTER = ROOT / 'models/picture_dino.pt'


class PictureEncoder(nn.Module):
    def __init__(self, base=BASE):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(str(base), local_files_only=True)
        self.encoder.requires_grad_(False)
        for layer in self.encoder.encoder.layer[-2:]:
            layer.requires_grad_(True)
        dim = self.encoder.config.hidden_size
        groups = [(s,) for s in CENTER_SLOTS] + list(EDGE_SLOTS) + list(CORNER_SLOTS)
        pool = torch.zeros(26, 54)
        for i, group in enumerate(groups):
            pool[i, list(group)] = 1 / len(group)
        self.register_buffer('pool', pool, persistent=False)
        self.reduce = nn.Linear(dim, 128)
        self.graph = nn.TransformerEncoderLayer(128, 4, 256, dropout=0.05, batch_first=True,
                                               norm_first=True, activation='gelu')
        self.semantic = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128))
        self.orientation = nn.Linear(256, 4)
        self.seam = nn.Sequential(nn.LayerNorm(dim + 256), nn.Linear(dim + 256, 256),
                                  nn.GELU(), nn.Linear(256, 128))
        self.register_buffer('mean', torch.tensor([.485,.456,.406])[None,:,None,None], persistent=False)
        self.register_buffer('std', torch.tensor([.229,.224,.225])[None,:,None,None], persistent=False)

    def forward(self, x):
        # Every batch consists of whole scrambled cubes in URFDLB slot order.
        t = self.encoder((x - self.mean) / self.std).last_hidden_state
        cls = self.reduce(t[:, 0]).reshape(-1, 54, 128)
        nodes = self.graph(self.pool @ cls)
        local = torch.cat((cls, (self.pool.T > 0).to(cls.dtype) @ nodes), -1).flatten(0, 1)
        grid = t[:, 1:].reshape(len(x), x.shape[-1] // 14, -1, t.shape[-1])
        bands = torch.stack([grid[:,0], grid[:,:,-1], grid[:,-1], grid[:,:,0]], 1).mean(2)
        edge = self.seam(torch.cat([bands, local[:,None].expand(-1,4,-1)], -1))
        return (F.normalize(self.semantic(local).float(), dim=-1),
                F.normalize(edge.float(), dim=-1), self.orientation(local).float())


_V4_TO_V5_ATTN = (
    ('.attention.attention.query.', '.attention.q_proj.'),
    ('.attention.attention.key.', '.attention.k_proj.'),
    ('.attention.attention.value.', '.attention.v_proj.'),
    ('.attention.output.dense.', '.attention.o_proj.'),
)


def _remap_adapter_keys(params, expected_keys):
    """Map Dinov2Attention parameter names seamlessly between transformers v4 and v5."""
    if set(params) == expected_keys:
        return params
    mapped = {}
    for k, v in params.items():
        nk = k
        for old, new in _V4_TO_V5_ATTN:
            if old in nk:
                nk = nk.replace(old, new)
                break
        mapped[nk] = v
    if set(mapped) == expected_keys:
        return mapped
    return params


@lru_cache(maxsize=1)
def load_encoder():
    model = PictureEncoder()
    params = torch.load(ADAPTER, weights_only=True, map_location='cpu')['parameters']
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    params = _remap_adapter_keys(params, expected)
    if set(params) != expected:
        raise ValueError('Incompatible picture encoder checkpoint')
    model.load_state_dict(params, strict=False)
    return model.eval().to('cuda' if torch.cuda.is_available() else 'cpu')


@torch.inference_mode()
def affinities(patches):
    model = load_encoder()
    array = np.stack([cv2.resize(p, (112,112), interpolation=cv2.INTER_AREA) for p in patches])
    x = torch.as_tensor(array, device=model.mean.device).permute(0,3,1,2).float() / 255
    sem, edges, _ = model(x)
    return (1 - sem @ sem.T).cpu().numpy(), edges.cpu().numpy()
