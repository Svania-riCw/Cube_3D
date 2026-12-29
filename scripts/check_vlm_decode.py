"""Cheap CPU invariant tests for the cubie decoder, independent of Qwen."""
import random
import numpy as np
from cube_model import generate_scramble
from vlm_cube_decode import ORDER, predict_and_verify

random.seed(675)
for k in range(32):
    state,_=generate_scramble()
    scores=np.eye(6)[[ORDER.index(x) for x in state]]
    assert predict_and_verify(scores)['state']==state
    scores[(k*7)%54,:]=0
    assert predict_and_verify(scores)['state']==state
print('64 recovery and replay checks pass')
