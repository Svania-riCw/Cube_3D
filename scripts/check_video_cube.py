"""Exercise unknown orientation, missed stickers, gaps and a completely absent face."""
import random
import numpy as np
from cube_model import generate_scramble, SOLVED_STATE, apply_moves
from temporal_reconstruction import NEXT, FACE, ORDER, PERM, reconstruct
from vlm_cube_decode import decode

random.seed(25)
rng=np.random.default_rng(3440)
for start in range(24):
    state,_=generate_scramble()
    path=[start]
    actions=[]
    while len(set(FACE[path]))<6 or len(path)<14:
        action=int(rng.integers(7))
        actions.append(action)
        path.append(NEXT[path[-1],action])
    scores=np.zeros((len(path),3,9,6))
    state_ids=np.array([ORDER.index(v) for v in state]).reshape(6,9)
    for i,p in enumerate(path):
        observed=state_ids[FACE[p],np.argsort(PERM[p])]
        scores[i]=np.eye(6)[observed]*12.
    obs=dict(scores=scores,visibility=np.ones(scores.shape[:-1]),pose=np.eye(24)[path]*12.,
             action=np.eye(7)[actions]*12.)
    # Make the middle image confidently wrong but fully occluded.
    scores[:,1]=np.roll(scores[:,1],1,axis=-1)
    obs['visibility'][:,1]=0
    result=reconstruct(obs)
    assert result['ok'] and result['state']==state and apply_moves(state,result['moves'])==SOLVED_STATE
    obs['visibility'][FACE[path]==4]=0
    assert not reconstruct(obs)['ok']
    raw=np.eye(6)[state_ids].reshape(54,6)
    assert decode(raw,True)[2]>0
    assert decode(0*raw,True)[2]==0
print('24 initial poses, occluded middle views, missing-face abstention and tied legal states passed')
