"""Rebuild 24 exhibition maps and compare models with identical evaluation grids."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch.nn.functional import interpolate
from train_depth_v3 import TinyDepthNetV3, N, v2


def get_model(root, name):
    if name == 'v2':
        net = v2.TinyDepthNetV2()
        layers = json.loads(v2.WEIGHTS_OUT.read_text())['layers']
        state = {}
        for key, a in layers.items():
            data = np.frombuffer(base64.b64decode(a['b64']), np.float16).reshape(a['shape'])
            key = key if key.startswith('head.') else key.replace('.', '.conv.')
            state[key] = torch.from_numpy(data.astype('f'))
    else:
        net = TinyDepthNetV3()
        state = torch.load(root / (name + '.pt'), weights_only=True, map_location='cpu')
    net.load_state_dict(state)
    return net.eval()


def metrics(y, prediction):
    # One Pearson correlation per view. MAE uses a positive affine alignment.
    a, b = [v.reshape(len(v), -1).double() for v in (prediction, y)]
    a, b = [x - x.mean(1, keepdim=True) for x in (a,b)]
    cov = (a*b).mean(1)
    var = a.square().mean(1).clamp_min(1e-10)
    corr = cov / (var*b.square().mean(1)).clamp_min(1e-16).sqrt()
    error = (a*(cov/var).clamp_min(0)[:,None]-b).abs().mean()
    return dict(views=len(y), pearson=round(float(corr.mean()), 5), aligned_mae=round(float(error), 5))


@torch.inference_mode()
def main(root, out):
    torch.set_num_threads(2)
    out.mkdir(exist_ok=True, parents=True)
    v2.IMG_SIZE = N
    art = v2.load_ch04_benchmark_images()
    rgb, da2 = [torch.from_numpy(np.concatenate(x)) for x in zip(*art.values())]
    test = torch.from_numpy(np.load(root/'test.npy')).float()/255
    all_metrics = {}
    for name in ('v2','scratch','distill'):
        net = get_model(root, name)
        def infer(x):
            if name == 'v2':
                x = interpolate(x, (80,80), mode='bilinear', align_corners=False, antialias=True)
                return interpolate(net(x), (N,N), mode='bilinear', align_corners=False)[:,0]
            return net(x)[:,0]
        pred = torch.cat([infer(x) for x in test[:,:3].split(8)])
        maps = infer(rgb)
        result = dict(glb=metrics(test[:,3], pred), gallery=metrics(da2,maps))
        for i, theme in enumerate(art):
            sl = slice(i*6, i*6+6)
            result[theme] = metrics(da2[sl], maps[sl])
        if name != 'v2':
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            session = ort.InferenceSession(str(root/(name+'.onnx')), opts, providers=['CPUExecutionProvider'])
            check = np.stack([session.run(None, {'rgb':x[None].numpy()})[0][0,0] for x in rgb])
            result['onnx_max_error'] = float(np.abs(check-maps.numpy()).max())
            assert result['onnx_max_error'] < 1e-4
            lo,hi = np.quantile(check,[.02,.98],axis=(1,2),keepdims=True)
            depth = np.rint(np.clip((check-lo)/(hi-lo).clip(1e-6),0,1)*255).astype('uint8')
            (out/(name+'.bin')).write_bytes(depth.tobytes())
        all_metrics[name] = result
        print(name, result, flush=True)
    (out/'metrics.json').write_text(json.dumps(all_metrics, indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=v2.ROOT/'continuum'/'depth')
    args=p.parse_args()
    main(args.root,args.out)
