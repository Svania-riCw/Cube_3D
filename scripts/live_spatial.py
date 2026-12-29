"""Windowed spatial inference alongside the rectified live camera observations."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import logging

import cv2
import numpy as np

from stream_cube import Stream, ORDER, NAMES, TARGET

pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='spatial54')
init_lock = Lock()
loading = None


def _load():
    from spatial_cpu import SpatialReader
    return SpatialReader()


def prepare():
    global loading
    with init_lock:
        if loading is None:
            loading = pool.submit(_load)
        if not loading.done():
            return False
        try:
            loading.result()
        except Exception as exc:
            logging.exception('Spatial model initialization failed')
            loading = None
            raise RuntimeError('Spatial model unavailable') from exc
        return True


def consistent(proposed, observed):
    """Check the independent rectified colors without assuming a shared face roll."""
    for j in range(0, 54, 9):
        real = np.array(list(observed[j:j+9])).reshape(3,3)
        if (real=='?').sum()>2:
            return False
        colors = np.array(list(proposed[j:j+9])).reshape(3,3)
        if not any(np.all((real=='?') | (np.rot90(colors,k)==real)) for k in range(4)):
            return False
    return True


class SpatialStream:
    branch = 'spatial'

    def __init__(self, reader=None):
        self.reader = reader if reader is not None else loading.result()
        self.camera = Stream()
        self.pending = None
        self.state = self.readout = self.solution = None
        self.frames = deque(maxlen=76)
        self.windows = self.views = self.failures = 0
        self.bounds = None
        self.last_seen = 0
        self.closed = False

    @property
    def updated(self):
        return self.camera.updated

    def crop(self, rgb, boxes):
        h,w = rgb.shape[:2]
        if boxes:
            box = np.asarray(boxes[0]['points'])*[w,h]
            width = np.linalg.norm(box-np.roll(box,1,axis=0),axis=1).max()
            current = np.r_[box.mean(0), width*1.68]
            self.bounds = current if self.bounds is None else .65*current+.35*self.bounds
            self.last_seen = self.camera.frames
        if self.bounds is None or self.camera.frames-self.last_seen>6:
            self.bounds = None
            return None
        x,y,size = self.bounds
        scale = 96/max(size,1)
        mat = np.array([[scale,0,48-x*scale],[0,scale,48-y*scale]])
        return cv2.warpAffine(rgb,mat,(96,96),borderMode=cv2.BORDER_REPLICATE)

    def collect(self):
        if self.pending is not None and self.pending.done():
            try:
                self.state, result = self.pending.result()
                self.windows += 1
                if result:
                    self.readout = result
                    self.views += result['views']
            except Exception:
                self.failures += 1
                logging.exception('Spatial inference failed')
            self.pending = None

    def update(self, net, rgb):
        if self.solution or self.closed:
            return self.status()
        self.collect()
        camera = self.camera.update(net, rgb)
        frame = self.crop(rgb, camera['boxes'])
        if frame is not None:
            info = None
            if camera['boxes']:
                primary = camera['boxes'][0]
                quad = np.float32(primary['points'])*np.float32([rgb.shape[1],rgb.shape[0]])
                patch = cv2.warpPerspective(rgb,cv2.getPerspectiveTransform(quad,TARGET),(96,96))
                info = primary['face'], primary['score'], patch
            self.frames.append((frame,info))
        if not self.pending and len(self.frames)>=24 and not self.failures:
            pixels, evidence = zip(*self.frames)
            self.pending = pool.submit(self.reader.analyze, pixels, self.state, evidence)
            self.frames.clear()
        return self.status()

    def finish(self):
        self.closed = True
        self.collect()
        if self.pending:
            self.pending.cancel()
            self.pending = None
        self.frames.clear()
        return self.status()

    def status(self):
        cam = self.camera.status()
        proposal = self.readout and self.readout['proposal']
        if self.solution is None:
            if proposal and consistent(proposal[0], cam['board']):
                self.solution = dict(state=proposal[0], moves=proposal[1], source='spatial54')
            elif cam['solution'] and (self.views or self.failures or self.closed or self.windows>=2):
                self.solution = dict(cam['solution'], source='camera-consensus')
        cam['spatial'] = dict(windows=self.windows, views=self.views, busy=bool(self.pending),
                              errors=self.failures, suggested=self.readout['order'][:2] if self.readout else '',
                              candidate=bool(proposal), matched=bool(self.solution and self.solution['source']=='spatial54'))
        cam['solution'] = self.solution
        if self.solution:
            cam.update(board=self.solution['state'],target='',missing=[],guide='六面已对齐。')
        elif cam['frames'] and self.camera.solution:
            cam.update(target='',guide='六面已采集，正在等待空间记忆复核。')
        elif self.readout:
            need = cam['missing'] or [c for i,c in enumerate(ORDER) if '?' in cam['board'][9*i:9*i+9]]
            choice = [c for c in self.readout['order'] if c in need] or list(self.readout['order'])
            focus = choice[0]
            cam.update(target=focus, guide=f'请展示{NAMES[focus]}色中心面，露出四角，稳住半秒。')
        return cam
