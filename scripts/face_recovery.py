"""Recover a confused centre from repeated, rotation-equivalent ring patterns."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from stream_cube import ORDER, exact

ROTATIONS=np.stack([np.rot90(np.arange(9).reshape(3,3),i).flatten() for i in range(4)])
RING=[0,1,2,3,5,6,7,8]


def separate_faces(seen):
    # Match by all eight non-centre stickers, independent of predicted face.
    rows=[row for pool in seen.values() for row in sorted(pool,key=lambda r:-r[1])[:15]]
    if len(rows)<12:
        return None
    time,quality,cells,_=map(np.asarray,zip(*rows))
    ring=cells[:,ROTATIONS][:,:,RING,:]
    visible=ring.max(-1)
    # Compare four possible rolls. Discount invisible stickers, reject strong conflicts.
    n=len(rows)
    dot=(ring.reshape(n*4,-1)@ring[:,0].reshape(n,-1).T).reshape(n,4,n)
    sup=(visible.reshape(n*4,-1)@visible[:,0].T).reshape(n,4,n)
    match=2*dot-sup
    turns=match.argmax(1)
    best=match.max(1)
    usable=best>3.6
    groups=[]
    alive=np.ones(n,dtype=bool)
    for _ in range(6):
        votes=np.where(alive,(quality[:,None]*usable*alive[:,None]).sum(0),-1)
        reference=votes.argmax()
        members=np.flatnonzero(usable[:,reference]&alive)
        if len(np.unique(time[members]))<2:
            return None
        selected=cells[members[:,None],ROTATIONS[turns[members,reference]]]
        weights=quality[members,None]*selected.max(-1)
        aggregate=(selected*weights[:,:,None]).sum(0)
        aggregate/=np.maximum(aggregate.sum(-1,keepdims=True),1e-6)
        groups.append(aggregate)
        alive[best[:,reference]>2.1]=False
        alive[reference]=False
    groups=np.stack(groups)
    center=groups[:,4,:]
    _,rows=linear_sum_assignment(-np.log(center.T+.001))
    if center[rows,np.arange(6)].min()<.025:
        return None
    reordered=groups[rows]
    reordered[:,4]=np.eye(6)
    return reordered.reshape(54,6)


def two_step(scores):
    """For one surplus color, consider a single intermediate color as well."""
    raw=scores.argmax(1)
    count=np.bincount(raw,minlength=6)
    if sorted(count)!=[8,9,9,9,9,10]:
        return None
    over,under=count.argmax(),count.argmin()
    uncertain=(scores.max(1)<.94)
    candidates=[]
    for i in np.flatnonzero((raw==over)&uncertain):
        for j in np.flatnonzero((raw!=over)&(raw!=under)&uncertain):
            if scores[i,raw[j]]<.045 or scores[j,under]<.045:
                continue
            cost=np.log(scores[i,over]/scores[i,raw[j]])+np.log(scores[j,raw[j]]/scores[j,under])
            if cost<4.0:
                candidates.append((cost,int(i),int(j)))
    accepted={}
    for cost,i,j in sorted(candidates)[:12]:
        proposal=raw.copy()
        proposal[i],proposal[j]=raw[j],under
        result=exact(''.join(ORDER[k] for k in proposal))
        if result:
            accepted[result['state']]=dict(result,inferred=[i,j],source='neural')
    return next(iter(accepted.values())) if len(accepted)==1 else None
