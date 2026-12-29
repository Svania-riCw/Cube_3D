"""Disambiguate legal face orientations by measuring a common edge in one frame."""
from collections import defaultdict,deque
from functools import lru_cache
from itertools import combinations

import numpy as np
from cube_model import SOLVED_STATE, apply_moves, validate_and_solve
from cube_topology import FACE_NORMALS, are_adjacent, cam_up_to_rot_cw90
from orientation_solver import solve_face_orientations
from stream_cube import ORDER, NAMES


@lru_cache(256)
def possibilities(board):
    if '?' in board or any(board.count(c)!=9 for c in ORDER):
        return ()
    states=solve_face_orientations(board,include_states=True).get('states',[])
    return tuple(sorted(set(states)))


def shared_edge(a,b):
    # The common edge travels in opposite directions in two clockwise quads.
    a,b=np.asarray(a),np.asarray(b)
    d=np.linalg.norm(a[:,None]-b[None],axis=-1)
    costs=np.maximum(np.roll(d,-1,axis=0),np.roll(d,-1,axis=1))
    i,j=np.unravel_index(costs.argmin(),costs.shape)
    length=min(np.linalg.norm(q[k]-q[(k+1)%4]) for q,k in [(a,i),(b,j)])
    if length<10 or costs[i,j]>.23*length:
        return None
    edge=a[(i+1)%4]-a[i]
    direction=b.mean(0)-a[i]
    if edge[0]*direction[1]-edge[1]*direction[0]>=0:
        return None
    return int(i),int(j)


@lru_cache(16)
def pair_indices(edges):
    grid=np.arange(54).reshape(6,3,3)
    def observed(a,b,edge):
        roll=cam_up_to_rot_cw90(a,FACE_NORMALS[b])-edge
        return np.rot90(grid[ORDER.index(a)],roll).flatten()
    return np.stack([np.r_[observed(a,b,edges[0]),observed(b,a,edges[1])]
                     for a in ORDER for b in ORDER if are_adjacent(a,b)])


class AdjacentEvidence:
    def __init__(self):
        self.rows=defaultdict(lambda:deque(maxlen=12))
        self.request=None

    def observe(self,observations,frame):
        for a,b in combinations(observations,2):
            qa,pa=observations[a]
            qb,pb=observations[b]
            if min(pa[4].max(),pb[4].max())<.45:
                continue
            edges=shared_edge(qa,qb)
            if edges is None:
                continue
            self.rows[edges].append((frame,np.stack([pa,pb])))

    def decide(self,states):
        self.request=None
        if len(states)<2:
            return None
        patterns=np.array([[ORDER.index(c) for c in state] for state in states]).reshape(len(states),6,9)
        differing=(patterns!=patterns[:1]).any(0)
        self.request=ORDER[differing.sum(1).argmax()]
        votes=defaultdict(set)
        for edges,pairs in self.rows.items():
            # Score both observed faces jointly for all 24 ordered neighbour
            # pairs. A centre misclassification must not dictate the roll.
            expected=patterns.reshape(len(states),54)[:,pair_indices(edges)]
            for frame,probs in pairs:
                support=probs.reshape(18,6)[np.arange(18),expected]
                scores=np.log(support+.012).sum(-1)
                per_state=scores.max(1)
                top=per_state.argmax()
                best=support[top,scores[top].argmax()].reshape(2,9)
                counts=(best>.45).sum(1)
                if counts.min()<5 or counts.sum()<13:
                    continue
                if per_state[top]-np.partition(per_state,-2)[-2]<3.5:
                    continue
                votes[top].add(frame)
        if not votes:
            return None
        winner=max(votes,key=lambda k:len(votes[k]))
        # A single mistaken neighbour colour can reverse a roll vote.
        # Count distinct frames only. A conflict needs a 3:1 majority.
        against=set().union(*(v for k,v in votes.items() if k!=winner))
        frames=votes[winner]-against
        if len(frames)<max(2,3*len(against)):
            return None
        state=states[winner]
        result=validate_and_solve(state)
        if not result['ok'] or apply_moves(state,result['moves'])!=SOLVED_STATE:
            return None
        return dict(state=state,moves=result['moves'],mirror=False,inferred=[],shared_edge=True,source='recovery')

    def guide(self):
        return f'请让{NAMES[self.request]}色中心面和旁边一个面同时入镜，露出两面的公共边。'
