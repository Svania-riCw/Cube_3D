"""Learned sticker evidence with quarter-turn averaging, no HSV fallback."""
from pathlib import Path
import cv2
import numpy as np
import torch

from dense_face_net import FaceNet
from stream_cube import Stream, ORDER

WEIGHTS=Path(__file__).resolve().parents[1]/'models/cube_vlm/spatial54/camera_v3'


class FaceReader:
    def __init__(self,files):
        self.models=[]
        for path in files:
            model=FaceNet()
            model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            self.models.append(model.eval().requires_grad_(False))

    @torch.inference_mode()
    def predict(self,patches):
        small=np.stack([cv2.resize(p,(48,48),interpolation=cv2.INTER_AREA) for p in patches])
        x=torch.from_numpy(small).permute(0,3,1,2).float()/255.
        batch=torch.cat([torch.rot90(x,k,(2,3)) for k in range(4)])
        scores=sum(m(batch).softmax(-1) for m in self.models)/len(self.models)
        parts=scores.reshape(4,len(x),3,3,7)
        scores=sum(torch.rot90(parts[k],-k,(1,2)) for k in range(4))/4
        return scores.reshape(len(x),9,7).numpy()[:,:,:6]


class NeuralStream(Stream):
    branch='neural'
    def __init__(self,reader):
        super().__init__()
        self.reader=reader

    def read_cells(self,patch):
        return self.reader.predict([patch])[0]

    min_views=2

    def resolve(self):
        result=super().resolve()
        if result:
            return dict(result,source='neural')
        scores=np.concatenate([self.scores[c] for c in ORDER])
        return reconcile(scores)


def reconcile(scores):
    """Check all minimum-edit assignments for at most two uncertain stickers."""
    from itertools import combinations, permutations, product
    from stream_cube import exact
    from orientation_solver import solve_face_orientations
    raw=scores.argmax(1)
    counts=np.bincount(raw,minlength=6)
    missing=np.repeat(np.arange(6),np.maximum(9-counts,0))
    if len(missing)>2:
        return None
    sort=np.sort(scores,axis=1)
    weak=(sort[:,-1]-sort[:,-2])<.48
    if (sort[:,-1]-sort[:,-2]<.17).sum()>2:
        return None
    options=[]
    for color in np.flatnonzero(counts>9):
        ids=np.flatnonzero((raw==color)&weak)
        options.append(list(combinations(ids,int(counts[color]-9))))
    valid={}
    for pieces in product(*options):
        ids=[int(i) for group in pieces for i in group]
        for fill in set(permutations(missing)):
            if any(scores[i,c]<.055 for i,c in zip(ids,fill)):
                continue
            pred=raw.copy()
            pred[ids]=list(fill)
            state=''.join(ORDER[c] for c in pred)
            result=exact(state)
            if not result:
                if solve_face_orientations(state)['ok'] or solve_face_orientations(
                        ''.join(np.array(list(state)).reshape(6,3,3)[:,:,::-1].flat))['ok']:
                    return None
                continue
            inferred=sorted(set(ids)|set(np.flatnonzero(sort[:,-1]-sort[:,-2]<.17).tolist()))
            if len(inferred)>2:
                return None
            valid[result['state']]=dict(result,source='neural',inferred=inferred)
    return next(iter(valid.values())) if len(valid)==1 else None


class RecoveryStream(NeuralStream):
    """Test a second grouping if hard centre assignment leaves a missing face."""
    branch="recovery"

    def __init__(self,reader):
        super().__init__(reader)
        self.recovered=None
        self.last_recovery=None
        from adjacent_faces import AdjacentEvidence
        self.edges=AdjacentEvidence()

    def observe_geometry(self,observations):
        self.edges.observe(observations,self.frames)

    def detect(self,net,rgb):
        from adjacent_faces import shared_edge
        from track_cube_video import candidates
        views=list(super().detect(net,rgb))
        yield from views
        if not self.edges.request or not views:
            return
        # The detector often reports only the most frontal face. Mask it for
        # a second detection pass, but read colors from the original image.
        primary=views[0][2]
        masked=rgb.copy()
        cv2.fillConvexPoly(masked,np.rint(primary).astype('int32'),(48,48,48))
        for mode in (0,1,2):
            if mode==0:
                image=masked
            elif mode==1:
                image=cv2.convertScaleAbs(masked,alpha=1.55)
            else:
                image=cv2.flip(masked,1)
            for conf,ratio,quad in candidates(net,image):
                if mode==2:
                    quad=quad[[1,0,3,2]].copy()
                    quad[:,0]=rgb.shape[1]-1-quad[:,0]
                if conf>=.2 and ratio>=.38 and shared_edge(primary,quad) is not None:
                    yield conf,ratio,quad
                    return

    def resolve(self):
        from adjacent_faces import possibilities
        states=possibilities(self.board())
        self.edges.request=None
        if len(states)>1:
            return self.edges.decide(states)
        return super().resolve()

    def update(self,net,rgb):
        previous=self.version
        state=super().update(net,rgb)
        if self.solution or self.candidate or self.edges.request or self.version==previous or len(self.faces)<5:
            return state
        from face_recovery import separate_faces,two_step
        result=None
        if len(self.faces)==6 and min(f[1] for f in self.faces.values())>=self.min_views:
            scores=np.concatenate([self.scores[c] for c in ORDER])
            result=two_step(scores)
        if not result and self.frames%3!=0:
            scores=separate_faces(self.seen)
            if scores is not None:
                result=reconcile(scores)
        if result:
            if self.recovered==result['state'] and self.frames>self.last_recovery:
                self.solution=result
                return self.status()
            self.recovered=result['state']
            self.last_recovery=self.frames
        elif self.frames%3!=0:
            self.recovered=None
        return state

    def status(self):
        state=super().status()
        if self.solution:
            self.solution['source']=self.branch
        if self.solution or self.candidate or len(self.faces)<6:
            return state
        if self.edges.request:
            state.update(target=self.edges.request,guide=self.edges.guide())
            return state
        from stream_cube import NAMES
        # Few independent views with strong disagreement take precedence.
        # If the evidence stays unchanged, rotate the prompt among weak faces.
        low=sorted(ORDER,key=lambda c:(self.faces[c][1],self.faces[c][2]))
        important=[c for c in low if self.faces[c][1]<4 or '?' in self.faces[c][0]]
        todo=important or low[:2]
        focus=todo[(self.frames//42)%len(todo)]
        state.update(target=focus,guide=f'请补拍{NAMES[focus]}色中心面，正对镜头，露出四角，稳住一秒。')
        return state
