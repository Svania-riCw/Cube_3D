"""Maximum likelihood decoding of a standard URFDLB cube from 54x6 scores.

The dynamic programs enforce one copy of each cubie, orientation sums, and
matching permutation parity. Only the camera orientation fixes the six centres.
"""
from functools import lru_cache
from itertools import combinations

import numpy as np
from kociemba.pykociemba.facecube import FaceCube

from cube_model import SOLVED_STATE, apply_moves, validate_and_solve

ORDER = 'URFDLB'


@lru_cache(None)
def transitions(n, size):
    """Index all predecessors by subset, permutation parity, and orientation sum."""
    result = []
    past = {0: 0}
    for count in range(1, n+1):
        combos = list(combinations(range(n), count))
        masks = [sum(1 << j for j in row) for row in combos]
        prev = np.array([[past[m ^ (1 << j)] for j in row] for row, m in zip(combos, masks)])
        p = np.arange(2)[None,:,None,None,None] ^ (np.arange(count-1,-1,-1)[None,None,None,:,None] % 2)
        r = (np.arange(size)[None,None,:,None,None] - np.arange(size)) % size
        src = (prev[:,None,None,:,None]*2 + p)*size + r
        choice = np.asarray(combos)[:,:,None]*size + np.arange(size)
        result.append((src.reshape(-1,count*size), choice.reshape(len(masks), -1)))
        past = {m: i for i,m in enumerate(masks)}
    return result


def assign(scores, slots, with_runner_up=False):
    n, size = slots.shape
    # A solved cubie's colours follow directly from the faces containing it.
    colors = np.stack([np.roll(slots//9, i, axis=1) for i in range(size)], 1).reshape(-1,size)
    weights = sum(scores[slots[:,j,None], colors[None,:,j]] for j in range(size))
    best = np.full(2*size, -np.inf)
    second = best.copy()
    best[0] = 0
    path = []
    for i, (src, choice) in enumerate(transitions(n,size)):
        candidates = best[src].reshape(len(choice),2*size,-1) + weights[i,choice][:,None,:]
        candidates = candidates.reshape(src.shape)
        if with_runner_up:
            # Two different paths can reach the same subset/parity/orientation.
            # Keep both scores so a close legal alternative triggers another look.
            alternate = second[src].reshape(len(choice),2*size,-1)+weights[i,choice][:,None,:]
            second = np.maximum(np.partition(candidates,-2,axis=1)[:,-2],
                                alternate.reshape(src.shape).max(axis=1))
        back = candidates.argmax(axis=1)
        best = candidates[np.arange(len(back)), back]
        path.append((src,choice,back))
    assignments = []
    for parity in range(2):
        dest = parity*size
        picked = []
        for src,choice,back in reversed(path):
            col = back[dest]
            picked.append(choice[dest//(2*size),col])
            dest = src[dest,col]
        assignments.append(colors[picked[::-1]])
    if with_runner_up:
        return best[::size], assignments, second[::size]
    return best[::size], assignments


def decode(scores, with_margin=False):
    scores = np.asarray(scores,dtype=np.float64).reshape(54,6)
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite model output')
    state = np.arange(54)//9
    corners = np.array(FaceCube.cornerFacelet)
    edges = np.array(FaceCube.edgeFacelet)
    a, ca, *second_c = assign(scores,corners,with_margin)
    b, ea, *second_e = assign(scores,edges,with_margin)
    parity = np.argmax(a+b)
    state[corners],state[edges] = ca[parity],ea[parity]
    raw = scores.argmax(1)
    result = ''.join(ORDER[j] for j in state), np.flatnonzero(raw!=state).tolist()
    if not with_margin:
        return result
    other=1-parity
    alternate=max(a[other]+b[other],second_c[0][parity]+b[parity],a[parity]+second_e[0][parity])
    return (*result,float(a[parity]+b[parity]-alternate))


def predict_and_verify(scores):
    scores = np.asarray(scores).reshape(54,6)
    state, corrected = decode(scores)
    raw = ''.join(ORDER[i] for i in scores.argmax(1))
    result = validate_and_solve(state)
    moves = result.get('moves', [])
    if not result['ok'] or apply_moves(state, moves)!=SOLVED_STATE:
        raise ValueError('Predicted state failed replay')
    # The legal projection is a candidate, not evidence of an accurate scan.
    gaps = np.sort(scores,axis=1)
    return dict(raw=raw, state=state, moves=moves, corrected=corrected,
                uncertain=np.argsort(gaps[:,-1]-gaps[:,-2])[:3].tolist())


def free_spin(scores):
    """Resolve unknown face identity and independent quarter turns, without a scramble."""
    from scipy.optimize import linear_sum_assignment
    from orientation_solver import solve_face_orientations

    s = np.asarray(scores,dtype=np.float64).reshape(6,9,6)
    if not np.isfinite(s).all():
        raise ValueError('Invalid scores')
    # Match centers one-to-one. A weak/missing center must not silently become a sixth view.
    _,order = linear_sum_assignment(-s[:,4].T)
    centers = s[:,4].argmax(-1)
    if len(set(centers.tolist()))<6:
        return dict(ok=False,error='中心色重复，请换个角度补拍。',missing=[ORDER[j] for j in set(range(6))-set(centers)])
    s=s[order].reshape(54,6)
    other=np.array([j for j in range(54) if j%9!=4])
    state=np.arange(54)//9
    _,matched=linear_sum_assignment(-s[other].repeat(8,axis=1))
    state[other]=matched//8
    loss=s[np.arange(54),state][:,None]-s
    swaps=loss[:,state]+loss[:,state].T
    pairs=sorted((swaps[i,j],i,j) for k,i in enumerate(other) for j in other[:k] if state[i]!=state[j])
    trials=[(0.,None,None)]+pairs[:16]
    for cost,i,j in trials:
        if cost>12:
            break
        candidate=state.copy()
        if i is not None:
            candidate[i],candidate[j]=state[j],state[i]
        changed=np.flatnonzero(candidate!=s.argmax(1))
        if len(changed)>6:
            continue
        text=''.join(ORDER[k] for k in candidate)
        alignment=solve_face_orientations(text)
        if not alignment['ok']:
            continue
        if alignment['num_valid_candidates']!=1:
            return dict(ok=False,error='朝向仍有多解，请用相邻两面共同入镜的三面模式，或手动确认朝向。',ambiguous=True)
        aligned=alignment['state']
        result=validate_and_solve(aligned)
        if result['ok'] and apply_moves(aligned,result['moves'])==SOLVED_STATE:
            return dict(ok=True,state=aligned,moves=result['moves'],order=order.tolist(),
                        rotations=alignment['rotations'],corrected=changed.tolist(),observed=text)
    confidence=np.sort(s,axis=1)
    weak=int(np.argmin(confidence[:,-1]-confidence[:,-2])//9)
    return dict(ok=False,error='未找到唯一可复原的状态，请补拍 '+ORDER[weak]+' 面。',missing=[ORDER[weak]])
