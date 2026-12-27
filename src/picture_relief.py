"""Full-face height fields. No access to reference art, slots or scramble history."""
import base64
import hashlib
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEPTH = ROOT / '.cube-local/depth'
CACHE = ROOT / 'web/assets/picture_cube/depth'
LOCK = Lock()
SIZE = 768


def key(rgb):
    return hashlib.sha256(b'cube-depth-v1' + np.ascontiguousarray(rgb).tobytes()).hexdigest()[:32]


@lru_cache(maxsize=1)
def _depth_model():
    import torch
    from transformers import AutoModelForDepthEstimation
    model = AutoModelForDepthEstimation.from_pretrained(str(DEPTH), local_files_only=True)
    return model.eval().to('cuda' if torch.cuda.is_available() else 'cpu')


def predict_depth(faces):
    import torch
    with LOCK, torch.inference_mode():
        model = _depth_model()
        pixels = np.stack([cv2.resize(rgb, (518,518), interpolation=cv2.INTER_AREA) for rgb in faces])
        x = torch.as_tensor(pixels, device=model.device).float()/255
        x = (x-x.new_tensor([.485,.456,.406])) / x.new_tensor([.229,.224,.225])
        x = x.permute(0,3,1,2)
        depth = model(torch.cat((x,x.flip(3)))).predicted_depth
        a, b = depth.chunk(2)
        return ((a+b.flip(2))*.5).cpu().numpy()


def height_field(rgb, depth):
    # A low-frequency height field carries volume. Fine ink strokes remain in
    # the normal map, avoiding tall spikes and staircase edges at grazing angles.
    gray = cv2.cvtColor(cv2.resize(rgb,(SIZE,SIZE)),cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    if depth is None:
        depth = cv2.GaussianBlur(1-gray, (0,0), 9)
    lo, hi = np.percentile(depth, (2,98))
    z = np.clip((depth-lo)/max(hi-lo,1e-5),0,1)
    z = cv2.resize(z,(SIZE,SIZE),interpolation=cv2.INTER_CUBIC)
    z = cv2.GaussianBlur(z,(0,0),3.2)
    detail = cv2.GaussianBlur(gray,(0,0),2)-cv2.GaussianBlur(gray,(0,0),9)
    return np.rint(255*np.clip(.10+.83*z-.23*detail,0,1)).astype(np.uint8)


def relief_urls(faces, allow_model=True):
    urls, missing = {}, {}
    for face, rgb in faces.items():
        name = key(rgb)+'.png'
        if (CACHE/name).is_file():
            urls[face] = '/assets/picture_cube/depth/'+name
        else:
            missing[face] = rgb
    source = 'Depth Anything V2'
    if missing:
        if allow_model and (DEPTH/'model.safetensors').is_file():
            predictions = predict_depth(list(missing.values()))
        else:
            source = '局部明暗浮雕'
            predictions = [None]*len(missing)
        for (face,rgb), z in zip(missing.items(),predictions):
            buf = cv2.imencode('.png',height_field(rgb,z))[1]
            urls[face]='data:image/png;base64,'+base64.b64encode(buf).decode()
    return urls, source
