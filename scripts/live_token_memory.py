"""One Qwen observation per incoming camera frame, without a camera fallback."""
import time
import numpy as np
import cv2
import torch

from spatial_tokens import Encoder, WEIGHTS
from stream_cube import TARGET
from eval_token_memory import heads, select_views, SpatialVotes
from stream_cube import ORDER, NAMES


class TokenReader:
    def __init__(self, shared=None, device='cpu'):
        self.encoder = Encoder(device, shared)
        self.models, _ = heads(WEIGHTS / 'spatial54/token_memory')

    @torch.inference_mode()
    def observe(self, frames, voter):
        enc = self.encoder
        images = []
        index = []
        for i,rgb in enumerate(frames):
            h, w = rgb.shape[:2]
            edge = min(h, w)
            x, y = (w-edge)//2, (h-edge)//2
            variants = [rgb, rgb[:, ::-1]]
            if h != w:
                variants.append(rgb[y:y+edge, x:x+edge])
            images.extend(variants)
            index.extend((i, view, x, y) for view in range(len(variants)))
        rows = []
        for pos, conf, ratio, q, patch in enc.detect(images):
            i, view, x, y = index[pos]
            rgb = frames[i]
            w = rgb.shape[1]
            if view == 1:
                q[:, 0] = w-1-q[:, 0]
                q = q[[1, 0, 3, 2]]
            elif view == 2:
                q = q + np.float32([x,y])
            if view:
                patch = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(q, TARGET), (96,96))
            rows.append((i, conf, ratio, q, patch))
        if not rows:
            return 0
        data = dict(frame=torch.tensor([r[0] for r in rows]),
                    conf=torch.tensor([r[1] for r in rows]),
                    ratio=torch.tensor([r[2] for r in rows]),
                    tokens=enc.encode(np.stack([r[-1] for r in rows])).cpu().half())
        count = 0
        for j, features in select_views(self.models, data):
            voter.push(features, rows[j][1], rows[j][2])
            count += 1
            if voter.solution:break
        return count


class TokenStream:
    def __init__(self, reader):
        self.reader = reader
        self.voter = SpatialVotes(reader.models)
        self.frames = self.views = 0
        self.updated = time.monotonic()
        self.readout = None

    def finish(self):
        self.voter.bank.clear()

    def update(self, net, rgb):
        frames = rgb if isinstance(rgb,list) else [rgb]
        bank = self.voter
        if not bank.solution:
            self.views += int(self.reader.observe(frames, bank))
            self.frames += len(frames)
        self.updated = time.monotonic()
        missing = [f for f, n in enumerate(bank.counts) if not n]
        focus = missing[0] if missing else int(np.argmin(bank.board.max(-1).mean(-1)))
        solution = bank.solution
        board = ''.join(ORDER[int(p.argmax())] if p.max() >= .5 else '?'
                        for face in bank.board for p in face)
        if solution:
            board = solution['state']
            solution = dict(state=board, moves=solution['moves'], source='spatial54',
                            edits=solution['edits'])
        self.readout = dict(board=board)
        guide = f'请展示{NAMES[ORDER[focus]]}色中心面，露出四角，停稳两秒。'
        return dict(board=board, solution=solution, frames=self.frames, boxes=[],
                    target='' if solution else ORDER[focus], missing=[ORDER[i] for i in missing],
                    guide='六面已对齐。' if solution else guide,
                    spatial=dict(windows=self.frames, views=self.views, errors=0, busy=False,
                                 engine='qwen-token-memory', matched=bool(solution)))
