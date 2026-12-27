"""Check the shipped exhibit without accessing the reference images during inference."""
import itertools
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from picture_center import legal_corrections
from picture_cube_solver import blind_solve_picture_cube, load_face_set, reconstruct_solved_face_images
from picture_exposure import fit_exposure
from picture_relief import CACHE, key
from supercube_model import SupercubeState, render_supercube_patches


def main():
    rng = random.Random(7)
    for _ in range(6):
        scores = np.array([[0]+[rng.uniform(-3,3) for _ in range(3)] for _ in range(6)])
        corrected = legal_corrections(scores)
        assert sum(corrected)%2 == 0
        def score(angles):
            return sum(scores[i,v] - bool(v) for i,v in enumerate(angles))
        assert abs(score(corrected)-max(score(a) for a in itertools.product(range(4),repeat=6) if sum(a)%2==0)) < 1e-6
    exhibit = CACHE.parent/'exhibit'
    recorded = json.loads((exhibit/'result.json').read_text())
    state = SupercubeState().apply_moves(recorded['scramble'])
    assert state.tile_ids == recorded['tile_ids'] and state.oris == recorded['oris']
    assert state.apply_moves(recorded['solve_result']['moves']).is_solved()
    images = load_face_set(str(CACHE.parent/'edo'),1152)
    observed = render_supercube_patches(images,state,384)
    small = [cv2.resize(p,(96,96),interpolation=cv2.INTER_AREA) for p in observed]
    assert fit_exposure(small,state) is None
    if '--predict' in sys.argv:
        prediction = blind_solve_picture_cube(small, mode='li_mgc_dino')
        assert state.apply_moves(prediction['solve_result']['moves']).is_solved()
        state = prediction['inferred_state']
    reconstructed = reconstruct_solved_face_images(observed,state)
    for f,face in reconstructed.items():
        assert np.array_equal(images[f],face)
        path = CACHE/(key(face)+'.png')
        assert path.exists() and recorded['height_maps'][f].endswith(path.name)
        assert cv2.imread(str(path),0).shape == (768,768)
        exported = cv2.cvtColor(cv2.imread(str(exhibit/(f+'.jpg'))),cv2.COLOR_BGR2RGB)
        assert cv2.PSNR(face,exported)>32
    print('PASS: legal center rotations, exhibit replay, reconstruction and height fields')


if __name__=='__main__':
    main()
