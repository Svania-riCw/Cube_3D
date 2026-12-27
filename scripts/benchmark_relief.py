"""Paired full solves and replay. Use torchrun for optional single-node data sharding."""
import json
import os
import random
import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from picture_cube_solver import blind_solve_picture_cube, evaluate_prediction, load_face_set
from supercube_model import generate_supercube_scramble, render_supercube_patches
from benchmark_picture_cube import apply_face_lighting_jitter


def cases():
    if '--holdout' in sys.argv:
        folder = ROOT/'.cube-local/flowers_holdout'
        files = sorted(folder.glob('*.jpg'))
        if len(files)!=288 or any((folder.parent/'flowers'/f.name).exists() for f in files):
            raise ValueError('Expected 288 separate test photographs')
        yield from mixed_cases(folder,'flowers_holdout',random.Random(97102))
        return
    rng = random.Random(376)
    for dataset in ('edo', 'art', 'photo'):
        faces = load_face_set(str(ROOT/'web/assets/picture_cube'/dataset), 1152 if dataset=='edo' else 576)
        for gap in (0, 6):
            for i in range(10):
                gt, _ = generate_supercube_scramble(20, rng)
                size = len(faces['U']) // 3
                tiles = render_supercube_patches(faces, gt, size, size*gap//96)
                if gap:
                    tiles = apply_face_lighting_jitter(tiles, rng)
                yield dataset+('_hard' if gap else '_clean'), i, gt, [
                    cv2.resize(t, (96,96), interpolation=cv2.INTER_AREA) for t in tiles]
    # These pictures are separate from DINO fine-tuning and the exhibit. They
    # are not a test set for the old DeepSeamNet, which was trained on them.
    yield from mixed_cases(ROOT/'data/picture_cube_train', 'mixed_hard',rng)
    flowers = ROOT/'.cube-local/flowers'
    if flowers.is_dir():
        yield from mixed_cases(flowers,'flowers_hard',random.Random(551))


def mixed_cases(folder, group, rng):
    files = sorted(folder.glob('*.jpg'))
    rng.shuffle(files)
    for i in range(len(files)//6):
        faces = {}
        for face, path in zip('URFDLB', files[6*i:6*i+6]):
            a = cv2.imread(str(path))
            h,w = a.shape[:2]
            r = min(h,w)//2
            crop = a[h//2-r:h//2+r,w//2-r:w//2+r,::-1]
            faces[face] = cv2.resize(crop, (288,288))
        gt,_ = generate_supercube_scramble(20, rng)
        yield group, i, gt, apply_face_lighting_jitter(render_supercube_patches(faces,gt,96,6),rng)


def run():
    world = int(os.environ.get('WORLD_SIZE',1))
    rank = int(os.environ.get('LOCAL_RANK',0))
    if world>1:
        import torch
        import torch.distributed as dist
        torch.cuda.set_device(rank)
        dist.init_process_group('gloo')
    cv2.setNumThreads(0)
    scores = {}
    for j,(group,i,gt,obs) in enumerate(cases()):
        if j%world!=rank:
            continue
        for mode in ('li_mgc','li_mgc_semantic','li_mgc_dino'):
            pred = blind_solve_picture_cube(obs,mode=mode)
            state = pred['inferred_state']
            for f, m in enumerate(pred['center_margins']):
                if m > -2.5:
                    print('check',group, i, f, round(m,3), 'final', state.oris[9*f+4]==gt.oris[9*f+4], flush=True)
            metrics = evaluate_prediction(gt,state)
            r = scores.setdefault(group,{}).setdefault(mode,dict(n=0,exact=0,correct_stickers=0,replayed=0))
            r['n'] += 1
            r['exact'] += int(metrics['exact_54'])
            r['correct_stickers'] += int(metrics['exact_stickers'])
            r['replayed'] += int(pred['ok'] and gt.apply_moves(pred['solve_result']['moves']).is_solved())
            if not metrics['exact_54']:
                print(group, i, mode, 'wrong cells', [k for k in range(54) if
                    (gt.tile_ids[k],gt.oris[k])!=(state.tile_ids[k],state.oris[k])], flush=True)
    if world>1:
        parts = [None]*world
        dist.all_gather_object(parts,scores)
        dist.destroy_process_group()
        if rank:
            return
        scores = {}
        for part in parts:
            for group, methods in part.items():
                for mode, counts in methods.items():
                    r = scores.setdefault(group,{}).setdefault(mode,{})
                    for k,n in counts.items():
                        r[k] = r.get(k,0)+n
    print(scores,flush=True)
    Path(sys.argv[1]).write_text(json.dumps(scores,indent=2)+'\n')


if __name__=='__main__':
    run()
