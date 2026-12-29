"""Use full-frame Qwen features and the learned corner head. No detector input."""
from pathlib import Path
import argparse
import sys
import torch
import numpy as np
from vlm_corners import Features,PoseTask,Corners

@torch.inference_mode()
def serve():
    parser = argparse.ArgumentParser()
    parser.add_argument('--visual', action='store_true')
    parser.add_argument('--corners', type=Path)
    parser.add_argument('--memory', type=Path)
    args = parser.parse_args()
    model=Features(Path('.cube-local/cv3/qwen'),task=PoseTask()).cuda().eval()
    model.visual_only=args.visual
    branch='visual' if model.visual_only else 'direct'
    folder = Path('models/cube_vlm')
    current = folder / 'handheld' / (branch + '.pt')
    default = current if current.is_file() else folder / branch / 'corners.pt'
    weights=torch.load(args.corners or default,map_location='cpu',weights_only=True)
    head=Corners(weights['project.0.weight'].numel())
    head.load_state_dict(weights)
    head.cuda().eval()
    if args.memory:
        from cube_vlm import Reader
        from train_face_memory import FaceMemory, describe, align
        reader = Reader(Path('.cube-local/cv3/qwen'), folder).cuda().eval()
        memory = FaceMemory()
        memory.load_state_dict(torch.load(args.memory, map_location='cpu', weights_only=True))
        memory.cuda().eval()
    print('READY',flush=True)
    while True:
        line=sys.stdin.buffer.readline()
        if not line:break
        if line.startswith(b'FACES ') and args.memory:
            visits = int(line.split()[1])
            if not 2 <= visits <= 5:
                raise ValueError('Invalid number of views')
            raw = sys.stdin.buffer.read(6 * visits * 96 * 96 * 3)
            crops = np.frombuffer(raw, np.uint8).reshape(-1, 96, 96, 3)
            feats = describe(reader, torch.from_numpy(crops.copy()).cuda())
            aligned, _ = align(feats.unflatten(0, (6, visits)))
            probs = memory(aligned).softmax(-1).cpu().numpy()
            print('FUSED', probs.tobytes().hex(), flush=True)
            continue
        n=int(line)
        if not 0<n<=32:raise ValueError('Invalid batch')
        raw=sys.stdin.buffer.read(n*320*320*3)
        x=torch.from_numpy(np.frombuffer(raw,np.uint8).copy().reshape(n,320,320,3)).cuda()
        out=head.decode(head(model(x))).cpu().numpy()
        print('PRED',out.tobytes().hex(),flush=True)

if __name__=='__main__':serve()
