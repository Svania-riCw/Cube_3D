"""Export only trials for which the predicted transformations solve the physical cube."""
import json,random,sys,argparse
from pathlib import Path
import cv2,numpy as np,torch
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'src'))
from supercube_model import SupercubeState,generate_supercube_scramble,render_supercube_patches
from picture_cube_solver import blind_solve_picture_cube,evaluate_prediction,reconstruct_solved_face_images
def solve(dest,seed,count):
    rng=random.Random(seed)
    faces={f:cv2.imread(str(root/'data'/(f+'.png')))[:,:,::-1].copy() for f in 'URFDLB'}
    data={'device':torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu','seed':seed,'trials':[]}
    print(data,flush=True)
    for i in range(count):
        expected,scramble=generate_supercube_scramble(8+i%4,rng)
        raw=render_supercube_patches(faces,expected,384,0)
        obs=[cv2.resize(p,(96,96),interpolation=cv2.INTER_AREA) for p in raw]
        res=blind_solve_picture_cube(obs,mode='li_mgc_dino')
        ev=evaluate_prediction(expected,res['inferred_state'])
        moves=res['solve_result'].get('moves',[])
        print(i,scramble,ev,len(moves),flush=True)
        ok=ev['exact_54'] and expected.apply_moves(moves).is_solved()
        if ok:
            assembled=reconstruct_solved_face_images(raw,res['inferred_state'])
            assert all(np.array_equal(assembled[f],faces[f]) for f in faces)
        data['trials'].append(dict(scramble=scramble,moves=moves,verified=ok,metrics=ev,
            timings=res['timings_ms'],ids=res['tile_ids'],rot=res['oris']))
        dest.write_text(json.dumps(data))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--seed',type=int,default=1062)
    p.add_argument('--count',type=int,default=12)
    a=p.parse_args()
    solve(a.dest,a.seed,a.count)
