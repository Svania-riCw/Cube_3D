"""Incremental colour evidence and exact, rotation-independent cube reconstruction."""
from collections import defaultdict
from functools import lru_cache
from time import monotonic

import cv2
import numpy as np

from cube_model import SOLVED_STATE, apply_moves, validate_and_solve
from fuse_cube_video import ORDER, calibrated_cells, consensus
from orientation_solver import solve_face_orientations
from track_cube_video import candidates

NAMES = dict(zip(ORDER, '白红绿黄橙蓝'))
TARGET = np.float32([[0,0], [95,0], [95,95], [0,95]])


def fuse_memory(patches, prediction):
    """Match the model's local face orientation to calibrated camera observations."""
    calibrated = calibrated_cells(patches).reshape(6, -1, 3, 3, 6)
    variants = np.stack([np.rot90(calibrated, k, (2, 3)) for k in range(4)], axis=2)
    variants = variants.reshape(6, -1, 4, 9, 6)
    agreement = np.einsum('ftrsc,fsc->ftr', variants, prediction)
    face, view = np.indices(agreement.shape[:2])
    aligned = variants[face, view, agreement.argmax(-1)]
    # Trust the camera most on saturated, unobstructed stickers. Let the model
    # resolve uncertain patches when the calibrated colour signal is weak.
    camera = aligned.mean(1)
    weight = camera.max(-1, keepdims=True).clip(0, 1)
    camera /= np.maximum(camera.sum(-1, keepdims=True), 1e-6)
    fused = camera * weight + prediction * (1 - weight)
    fused[:, 4] = np.eye(6)
    return fused


@lru_cache(128)
def exact(state):
    """Never turn a low-confidence guess into an apparently successful solve."""
    if '?' in state or any(state.count(c) != 9 for c in ORDER):
        return None
    valid = {}
    for mirror in (False, True):
        raw = np.array(list(state)).reshape(6,3,3)
        if mirror:
            raw = raw[:,:,::-1]
        fit = solve_face_orientations(''.join(raw.flat))
        if fit['ok']:
            if fit['num_valid_candidates'] != 1:
                return None
            valid[fit['state']] = mirror
    if len(valid) != 1:
        return None
    aligned, mirror = next(iter(valid.items()))
    solution = validate_and_solve(aligned)
    if not solution['ok'] or apply_moves(aligned,solution['moves']) != SOLVED_STATE:
        return None
    return dict(state=aligned, moves=solution['moves'], mirror=mirror)


class Stream:
    min_views = 3

    def __init__(self, memory=None, sticker_reader=None):
        self.memory = memory
        self.sticker_reader = sticker_reader
        self.patches = defaultdict(list)
        self.last_batch = None
        self.last_memory_frame = -10
        self.memory_candidate = None
        self.updated = monotonic()
        self.frames = 0
        self.seen = defaultdict(list)
        self.faces = {}
        self.scores = {}
        self.center = None
        self.candidate = None
        self.solution = None
        self.focus = ''
        self.boxes = []
        self.version = 0

    def detect(self, net, rgb):
        h,w = rgb.shape[:2]
        # Track a square crop in the original frame. Reacquire across the whole
        # field when a turn takes the cube out of view, or periodically for drift.
        side = min(w,h)
        if self.center is not None and self.frames % 9:
            x,y = np.clip(np.rint(self.center*[w,h]-side/2),0,[w-side,h-side]).astype(int)
            for conf,ratio,quad in candidates(net,rgb[y:y+side,x:x+side]):
                yield conf,ratio,quad+np.float32([x,y])
        else:
            yield from candidates(net,rgb)

    def warped(self, net, rgb):
        for conf,ratio,q in self.detect(net,rgb):
            if conf >= .17 and ratio >= .38:
                yield conf,ratio,q,cv2.warpPerspective(rgb,cv2.getPerspectiveTransform(q,TARGET),(96,96))

    def read_cells(self,patch):
        cells = calibrated_cells(patch[None])[0]
        return cells if self.sticker_reader is None else self.sticker_reader(patch,cells)

    def observe_geometry(self,observations):
        pass

    def resolve(self):
        state = self.board()
        inferred = []
        if state.count('?') == 1 and sorted(state.count(c) for c in ORDER) == [8,9,9,9,9,9]:
            inferred = [state.index('?')]
            state = state.replace('?',next(c for c in ORDER if state.count(c)==8))
        result = exact(state)
        return dict(result, inferred=inferred) if result else None

    def update(self, net, rgb):
        self.frames += 1
        self.updated = monotonic()
        if self.solution:
            return self.status()
        h,w = rgb.shape[:2]
        boxes, current = [], {}
        geometry = {}
        for conf,ratio,q,patch in self.warped(net,rgb):
            cells = self.read_cells(patch)
            purity = cells.max(1)
            if purity[4] < .29 or purity.mean() < .32:
                continue
            label = ORDER[cells[4].argmax()]
            dark = np.clip((90.-patch.max(2))/50,0,1)
            sep = sum(dark[lo:lo+8].mean()+dark[:,lo:lo+8].mean() for lo in (28,60))/4
            quality = float(conf * ratio**.5 * purity.mean()**2 * (.3+sep))
            if quality < .045 or (label in current and quality <= current[label][0]):
                continue
            current[label] = quality, cells, np.clip((purity-.18)/.48,0,1), patch
            geometry[label] = (q, cells)
            boxes.append(dict(face=label, points=(q/[w,h]).round(4).tolist(), score=quality))
        if len(geometry)>1:
            self.observe_geometry(geometry)
        self.boxes = sorted(boxes,key=lambda b:-b['score'])[:3]
        if boxes:
            self.center = np.mean(self.boxes[0]['points'],0)
        elif self.frames % 2 == 0:
            self.center = None
        for label, (quality,cells,confidence,patch) in current.items():
            if self.memory:
                pool = self.patches[label]
                pool.append((quality, self.frames, patch))
                pool.sort(key=lambda item: item[0], reverse=True)
                del pool[5:]
            rows = self.seen[label]
            rows.append((self.frames,quality,cells,confidence))
            # Bound compute, but allow better evidence from a later visit.
            if len(rows)>32:
                rows.pop(min(range(len(rows)-6),key=lambda i:rows[i][1]))
            if len(rows)<2:
                continue
            t,rank,obs,vis = map(np.asarray,zip(*rows))
            mode = consensus(obs,rank,vis,t)
            if mode is None:
                continue
            ref,weights,turns = mode
            reliable = weights>.01
            count = int(reliable.sum())
            ref[4]=np.eye(6)[ORDER.index(label)]
            gap=np.sort(ref,axis=1)
            margin=gap[:,-1]-gap[:,-2]
            chars=''.join(ORDER[c] if m>.17 else '?' for c,m in zip(ref.argmax(1),margin))
            self.faces[label] = (chars, count, float(margin.min()),int(margin.argmin()))
            self.scores[label] = ref
            self.version+=1
        if current and len(self.faces)==6:
            result = self.resolve() if min(v[1] for v in self.faces.values())>=self.min_views else None
            if result:
                if self.candidate and self.candidate['state']==result['state'] and self.version>self.last_vote:
                    self.solution=result
                elif not self.candidate or self.candidate['state']!=result['state']:
                    self.candidate=result
                    self.last_vote=self.version
            else:
                self.candidate=None
        if self.memory and current and not self.solution and not self.candidate:
            self.check_memory()
        return self.status()

    def check_memory(self):
        """Revisit partial or conflicting scans using the best available crops."""
        if len(self.patches) < 6 or self.frames - self.last_memory_frame < 6:
            return
        visits = min(map(len, self.patches.values()))
        if visits < 2:
            return
        batch = [item for face in ORDER for item in self.patches[face][:visits]]
        indices = frozenset(t for _, t, _ in batch)
        if indices == self.last_batch:
            return
        self.last_memory_frame = self.frames
        patches = np.stack([patch for _, _, patch in batch])
        scores = fuse_memory(patches, self.memory(patches))
        self.last_batch = indices
        colors = scores.argmax(-1)
        if scores.max(-1).min() < .55:
            self.memory_candidate = None
            return
        result = exact(''.join(ORDER[i] for i in colors.flat))
        if result and self.memory_candidate == result['state']:
            self.solution = dict(result, inferred=[], source='memory')
        self.memory_candidate = result['state'] if result else None

    def board(self):
        return ''.join(self.faces.get(c,('?'*9,))[0] for c in ORDER)

    def status(self):
        board = self.board()
        missing = [c for c in ORDER if c not in self.faces]
        weak = [c for c in ORDER if c in self.faces and
                (self.faces[c][1]<self.min_views or '?' in self.faces[c][0])]
        if self.solution:
            board = self.solution['state']
            target,guide = '', '六面已对齐，解法已通过复原回放。'
        elif self.candidate:
            target,guide = '', '正在复核，请保持画面稳定。'
        elif not self.faces and not self.boxes:
            target,guide = '', '让魔方靠近镜头，露出一个完整的面。'
        elif missing or weak:
            todo = missing or weak
            target = next((b['face'] for b in self.boxes if b['face'] in todo),todo[0])
            if any(b['face']==target for b in self.boxes):
                guide = f'请稳住{NAMES[target]}色中心面，露出四角。'
            else:
                guide = f'请把{NAMES[target]}色中心面转向镜头，停半秒。'
        else:
            target = min(self.faces,key=lambda f:self.faces[f][2])
            guide = f'朝向或颜色仍有冲突，请重看{NAMES[target]}色中心面，稍微改变角度。'
        return dict(board=board, boxes=self.boxes, frames=self.frames, target=target,
                    guide=guide, missing=missing, counts={k:v[1] for k,v in self.faces.items()},
                    solution=self.solution)
