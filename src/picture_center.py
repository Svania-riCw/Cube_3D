"""Rank all four center rotations on each reconstructed face."""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

CHECKPOINT = Path(__file__).resolve().parents[1]/'models/picture_center.pt'


def make_scorer(pretrained=False):
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def pair(x, k=2):
    flip = x.clone()
    n = x.size(-1)//3
    flip[:,:,n:2*n,n:2*n] = x[:,:,n:2*n,n:2*n].rot90(k,(2,3))
    faces = torch.cat((x,flip))
    return (faces - x.new_tensor([.485,.456,.406])[None,:,None,None]) / x.new_tensor([.229,.224,.225])[None,:,None,None]


@lru_cache(maxsize=1)
def load_scorer():
    model = make_scorer()
    model.load_state_dict(torch.load(CHECKPOINT,map_location='cpu',weights_only=True)['model'])
    return model.eval().to('cuda' if torch.cuda.is_available() else 'cpu')


@torch.inference_mode()
def rotation_scores(faces):
    model = load_scorer()
    x = np.stack([cv2.resize(a,(192,192),interpolation=cv2.INTER_AREA) for a in faces])
    x = torch.as_tensor(x,device=next(model.parameters()).device).permute(0,3,1,2).float()/255
    # Rotate the whole picture as a unit to reduce upright scene bias.
    batch = torch.cat([x.rot90(i,(2,3)) for i in range(4)])
    variants = [pair(batch,1), pair(batch,2)[len(batch):], pair(batch,3)[len(batch):]]
    scores = model(torch.cat(variants)).view(4,4,len(x)).mean(1).T
    return (scores - scores[:,0:1]).cpu().numpy()


def legal_corrections(scores, penalty=1.0):
    # For fixed edge and corner assignments a legal relative center change
    # must have even total rotation. Keep the best path for each parity.
    paths = {0:(0.,[])}
    for row in scores:
        nxt = {}
        for parity,(score,path) in paths.items():
            for turn, val in enumerate(row):
                target = parity ^ (turn % 2)
                weight = score + float(val) - (penalty if turn else 0)
                if target not in nxt or weight > nxt[target][0]:
                    nxt[target] = (weight,path+[turn])
        paths = nxt
    return paths[0][1]
