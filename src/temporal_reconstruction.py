"""Combine uncertain observations from a rigid spin into one physical cube."""
import numpy as np
from scipy.special import log_softmax, softmax

from cube_model import SOLVED_STATE, apply_moves, validate_and_solve
from cube_topology import FACE_NORMALS, cam_up_to_rot_cw90, rotate_grid_3x3
from vlm_cube_decode import decode, ORDER

POSES=[(f,u) for f in ORDER for u in ORDER if np.dot(FACE_NORMALS[f],FACE_NORMALS[u])==0]
FACE=np.array([ORDER.index(f) for f,u in POSES])
ROT=np.array([cam_up_to_rot_cw90(f,FACE_NORMALS[u]) for f,u in POSES])
PERM=np.array([rotate_grid_3x3(range(9),int(k)) for k in ROT])


def transitions():
    # One stationary action, then yaw left/right, pitch up/down and rolls.
    rows=[]
    for f,u in POSES:
        n,v=np.array(FACE_NORMALS[f]),np.array(FACE_NORMALS[u])
        r=np.cross(v,n)
        face=lambda normal: next(k for k,a in FACE_NORMALS.items() if a==tuple(normal))
        pairs=((n,v),(r,v),(-r,v),(-v,n),(v,-n),(n,-r),(n,r))
        rows.append([POSES.index((face(a),face(b))) for a,b in pairs])
    return np.array(rows)


NEXT=transitions()
PREV=np.argsort(NEXT,axis=0)


def infer_path(pose,action,centers):
    # Condition the 24-way pose posterior on the independent VLM observations.
    unary=log_softmax(pose/1.35,axis=1)+np.log(.01+centers[:,FACE])
    score=unary[0]
    trace=[]
    for k,move in enumerate(log_softmax(action/1.35,axis=1)):
        candidate=score[PREV]+move[None,:]
        choice=candidate.argmax(1)
        trace.append(PREV[np.arange(24),choice])
        score=candidate.max(1)+unary[k+1]
    path=[score.argmax()]
    for pred in reversed(trace):
        path.append(pred[path[-1]])
    return np.array(path[::-1])


def evidence(obs):
    logits=obs['scores'].astype('f')
    # Visibility is predicted separately for each of the nine sticker centres.
    # Saturate per-image likelihoods to limit the influence of confident glare.
    prob=softmax(logits/1.7,axis=-1)
    visible=obs['visibility'].astype('f')**2
    weights=np.ones(visible.shape[1])
    weights[[0,2]]=.65
    # Keep the peak and repeated frontal observations from overwhelming two side views.
    if len(weights)>3:
        weights[3:]=.72
    quality=visible*weights[None,:,None]
    quality*=np.maximum(.07,prob.max(-1)-1/6)
    sumq=quality.sum(1)
    colors=((prob*quality[:,:,:,None]).sum(1)+.004)/(sumq[:,:,None]+.024)
    path=infer_path(obs['pose'],obs['action'],colors[:,4])
    conf=np.clip(sumq/1.25,0,1)
    # Preserve the relative likelihood when the centre itself is hidden.
    c=colors[np.arange(len(path)),4,FACE[path]]
    trust=1-conf[:,4]*(1-c)
    vote=conf*trust[:,None]
    return path,colors,vote


def reconstruct(obs,min_gap=2.5):
    path,colors,vote=evidence(obs)
    accum=np.zeros((6,9,6))
    support=np.zeros((6,9))
    for k,p in enumerate(path):
        w=vote[k,PERM[p]]
        accum[FACE[p]]+=w[:,None]*np.log(.003+colors[k,PERM[p]])
        support[FACE[p]]+=w
    missing=np.flatnonzero(support.max(1)<.18)
    if len(missing):
        return dict(ok=False,reason='missing',faces=[ORDER[i] for i in missing])
    scores=accum/np.maximum(1.,support[:,:,None]**.65)
    scores[:,4]=np.eye(6)*10
    state,changed,gap=decode(scores,with_margin=True)
    ids=np.array([ORDER.index(c) for c in state])
    losses=(scores.max(2).flatten()-scores.reshape(54,6)[np.arange(54),ids])
    uncertain=np.flatnonzero(support.flatten()<.14)
    details=dict(gap=round(gap,4),changed=changed,weak=uncertain.tolist(),
                 penalty=round(float(losses.sum()),4),path=path.tolist())
    if gap<min_gap or len(uncertain)>8 or losses.sum()>19:
        return dict(ok=False,reason='uncertain',**details)
    answer=validate_and_solve(state)
    if not answer['ok'] or apply_moves(state,answer['moves'])!=SOLVED_STATE:
        raise RuntimeError('Invalid physical projection')
    return dict(ok=True,state=state,moves=answer['moves'],**details)
