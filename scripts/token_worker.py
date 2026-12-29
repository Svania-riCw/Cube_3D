"""Send JPEGs to one allocated Slurm GPU via stdio. Never write session data to disk."""
import atexit
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


class Worker:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.proc = self.init = None
        atexit.register(self.close)

    def close(self):
        p, self.proc = self.proc, None
        if p and p.poll() is None:
            p.stdin.close()
            try:
                p.wait(3)
            except subprocess.TimeoutExpired:
                p.terminate()

    def read(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not select.select([self.proc.stdout], [], [], max(0, deadline-time.monotonic()))[0]:
                break
            line = self.proc.stdout.readline()
            if not line:
                break
            if line.startswith(b'TOKEN '):
                return json.loads(line[6:])
        self.close()
        raise RuntimeError('GPU worker unavailable')

    def launch(self):
        root = Path(__file__).resolve().parents[1]
        job = os.environ['CUBE_TOKEN_JOB']
        card = int(os.getenv('CUBE_TOKEN_GPU', '0'))
        if not job.isdecimal() or not 0 <= card < 4:
            raise ValueError('Expected a four-card allocation and GPU ordinal')
        env = {k:os.environ[k] for k in ('USER','HOME','LOGNAME')}
        env.update(SHELL='/bin/bash',PATH='/opt/slurm/26.05.4/bin:/usr/bin:/bin',
                   SLURM_CONF='/etc/slurm/slurm.conf')
        cmd = ['srun','--overlap','--jobid='+job,'-n1','-c2','--gres=gpu:4',
               '--chdir='+str(root),'/usr/bin/env','CUDA_VISIBLE_DEVICES='+str(card),
               'OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','HF_HUB_OFFLINE=1',
               'PYTHONDONTWRITEBYTECODE=1','TOKENIZERS_PARALLELISM=false',
               'PYTHONPATH=src:scripts:.cube-local/journey:.cube-local/packages:.cube-local/cv3/lib',
               sys.executable,'-u','scripts/token_worker.py']
        self.proc = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        return self.read(120)['ready']

    def ready(self):
        if self.init is None:
            self.init = self.pool.submit(self.launch)
        if not self.init.done():
            return False
        try:
            if self.init.result() and self.proc and self.proc.poll() is None:
                return True
        except Exception:
            self.init = None
            raise
        self.init = None
        return False

    def request(self, action, key, jpeg=b''):
        if not self.proc or self.proc.poll() is not None:
            raise RuntimeError('Worker expired')
        self.proc.stdin.write(f'{action} {key} {len(jpeg)}\n'.encode()+jpeg)
        self.proc.stdin.flush()
        return self.read(12)


class RemoteStream:
    def __init__(self, worker, key):
        self.worker, self.key = worker, key
        self.updated = time.monotonic()
        if not worker.request('start',key).get('ready'):
            raise RuntimeError('Initialization failed')

    def frame(self, data):
        self.updated = time.monotonic()
        return self.worker.request('frame', self.key, data)

    def finish(self):
        try:
            self.worker.request('stop',self.key)
        except (RuntimeError,OSError):
            pass


def jpeg_frames(body):
    # A burst ends with little-endian image lengths, the count and a signature.
    import struct
    if not body.endswith(b'QBUR'):
        return [body]
    n = body[-5]
    if not 1 <= n <= 6 or len(body) < 4*n+5:
        return []
    sizes = struct.unpack('<'+'I'*n, body[-4*n-5:-5])
    if sum(sizes)+4*n+5 != len(body) or not min(sizes):
        return []
    frames = []
    offset = 0
    for size in sizes:
        frames.append(body[offset:offset+size])
        offset += size
    return frames


def serve():
    import cv2
    import numpy as np
    import torch
    from shared_camera_gpu import limit
    from live_token_memory import TokenReader, TokenStream
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    limit(2304)
    reader = TokenReader(device='cuda')
    sessions = {}
    def reply(value):
        print('TOKEN '+json.dumps(value), flush=True)
    reply(dict(ready=True))
    inp = sys.stdin.buffer
    while select.select([inp],[],[],600)[0]:
        header = inp.readline()
        if not header:break
        action, key, size = header.decode().split()
        if not 0 <= int(size) <= 524288:break
        body = inp.read(int(size))
        if action == 'start':
            sessions[key] = TokenStream(reader)
            reply(dict(ready=True))
        elif action == 'stop':
            sessions.pop(key, None)
            reply(dict(stopped=True))
        elif key not in sessions:
            reply(dict(error='试拍已结束，请重新打开摄像头。'))
        else:
            frames = []
            for jpeg in jpeg_frames(body):
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is None or max(img.shape[:2]) > 720:
                    frames.clear()
                    break
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not frames:
                reply(dict(error='无法读取相机画面。'))
                continue
            result = sessions[key].update(None, frames)
            result['spatial']['batch'] = 6
            reply(dict(**result, memoryBoard=result['board']))


if __name__=='__main__':
    serve()
