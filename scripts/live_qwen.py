"""Request corner coordinates over a private SSH stream to an allocated GPU."""
import atexit
import os
from pathlib import Path
import select
import shlex
import subprocess
import threading
import time

import cv2
import numpy as np

from stream_cube import Stream

ROOT = Path(__file__).resolve().parents[1]


class GPU:
    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()
        self.last = time.monotonic()
        self.host = os.getenv('CUBE_GPU_HOST')
        self.job = os.getenv('CUBE_GPU_JOB')
        self.enabled = bool(self.host and self.job and self.job.isdigit())
        if self.enabled:
            threading.Thread(target=self._reap,daemon=True).start()
            atexit.register(self.close)

    def _reap(self):
        while True:
            time.sleep(15)
            with self.lock:
                if time.monotonic()-self.last>180:
                    self.close()

    def close(self):
        if self.proc:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=3)
            except (OSError,subprocess.TimeoutExpired):
                self.proc.terminate()
            self.proc=None

    def _line(self,prefix,timeout):
        end=time.monotonic()+timeout
        while select.select([self.proc.stdout],[],[],max(0,end-time.monotonic()))[0]:
            line=self.proc.stdout.readline()
            if not line:
                break
            if line.startswith(prefix):
                return line[len(prefix):].strip()
        self.close()
        raise RuntimeError('GPU worker unavailable')

    def prepare(self,branch):
        with self.lock:
            self.last=time.monotonic()
            if self.proc and self.proc.poll() is None and self.branch==branch:
                return
            self.close()
            if not self.enabled:
                raise RuntimeError('No GPU configured')
            py=os.getenv('CUBE_GPU_PYTHON',str(ROOT.parent/'miniconda3/envs/rltf_verl/bin/python'))
            args=['/opt/slurm/26.05.4/bin/srun','--overlap','--jobid='+self.job,'-n1','-c3',
                  '/usr/bin/env','CUDA_VISIBLE_DEVICES=0',py,'-u','scripts/direct_view.py']
            if branch in ('visual', 'memory'):
                args.append('--visual')
            if branch == 'memory':
                args.extend(['--memory', 'models/cube_vlm/handheld/memory.pt'])
            cmd=('cd '+shlex.quote(str(ROOT))+' && export SLURM_CONF=/etc/slurm/slurm.conf '
                 'PYTHONPATH=$PWD/src:$PWD/.cube-local/cv3/lib OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 '
                 'HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false && exec '+shlex.join(args))
            self.proc=subprocess.Popen(['ssh','-T','-o','ClearAllForwardings=yes','-o','BatchMode=yes',
                '-o','ConnectTimeout=6',self.host,cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
            self.branch=branch
            self._line(b'READY',90)
            self.last=time.monotonic()

    def predict(self,rgb,branch):
        small=cv2.resize(rgb,(320,320),interpolation=cv2.INTER_AREA)
        return self.request(branch, b'1\n', small, b'PRED ')

    def fuse(self, patches):
        header = f'FACES {len(patches) // 6}\n'.encode()
        return self.request('memory', header, patches, b'FUSED ').reshape(6, 9, 6)

    def request(self, branch, header, images, prefix):
        with self.lock:
            if not self.proc or self.branch!=branch or self.proc.poll() is not None:
                raise RuntimeError('GPU worker expired')
            self.last=time.monotonic()
            try:
                self.proc.stdin.write(header + images.tobytes())
                self.proc.stdin.flush()
            except BrokenPipeError as exc:
                self.close()
                raise RuntimeError('GPU worker disconnected') from exc
            return np.frombuffer(bytes.fromhex(self._line(prefix,8).decode()),np.float32)


gpu=GPU()


class DirectStream(Stream):
    def __init__(self,branch):
        super().__init__(memory=gpu.fuse if branch == 'memory' else None)
        self.branch=branch

    def detect(self,net,rgb):
        row=gpu.predict(rgb,self.branch)
        yield from decode_corners(row, rgb.shape)


def decode_corners(row, shape):
    q = row[1:].reshape(4, 2) * np.float32([shape[1], shape[0]])
    if row[0] < .5 or not cv2.isContourConvex(q) or cv2.contourArea(q, oriented=True) <= 0:
        return
    edges = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
    yield float(row[0]), float(edges.min() / max(edges.max(), .001)), q
