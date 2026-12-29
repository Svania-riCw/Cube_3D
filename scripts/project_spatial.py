"""Optional in-memory VLM camera for the local /cube exhibit."""
import secrets
import os
from token_worker import Worker, RemoteStream
import threading
import time

import cv2
import numpy as np
from track_cube_video import ROOT, ort
from live_spatial import SpatialStream, prepare


class ProjectSpatial:
    def __init__(self):
        self.lock = threading.Lock()
        self.sessions = {}
        self.token_reader = None
        self.worker = Worker() if os.getenv('CUBE_TOKEN_JOB') else None
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.detector = ort.InferenceSession(str(ROOT / 'journey/data/pose.onnx'), opts,
                                             providers=['CPUExecutionProvider'])
        prepare()

    def handle(self, action, token, data):
        with self.lock:
            for key, stream in list(self.sessions.items()):
                if time.monotonic() - stream.updated > 120:
                    self.sessions.pop(key).finish()
            if action in ('start', 'start-token'):
                if (action != 'start-token' or not self.worker) and not prepare():
                    return dict(ready=False)
                if len(self.sessions) >= 4:
                    return dict(error='试拍正在使用，请稍后重试。')
                key = secrets.token_hex(24)
                if action == 'start-token' and self.worker:
                    try:
                        if not self.worker.ready():
                            return dict(ready=False)
                        self.sessions[key] = RemoteStream(self.worker, key)
                    except (RuntimeError, OSError):
                        return dict(error='GPU 暂时不可用，请使用常规试拍。')
                elif action == 'start-token':
                    import live_spatial
                    from live_token_memory import TokenReader, TokenStream
                    if self.token_reader is None:
                        self.token_reader = TokenReader(live_spatial.loading.result().extractor.reader)
                    self.sessions[key] = TokenStream(self.token_reader)
                else:
                    self.sessions[key] = SpatialStream()
                return dict(ready=True, session=key)
            stream = self.sessions.get(token)
            if stream is None:
                return dict(error='试拍已结束，请重新打开摄像头。')
            if action == 'stop':
                self.sessions.pop(token).finish()
                return dict(stopped=True)
            if action != 'frame' or not data.startswith(b'\xff\xd8'):
                raise ValueError()
            if isinstance(stream, RemoteStream):
                try:
                    return stream.frame(data)
                except (RuntimeError, OSError):
                    return dict(error='GPU 连接已中断，请重新试拍。')
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None or max(image.shape[:2]) > 720:
                raise ValueError()
            result = stream.update(self.detector, cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            # Keep the memory readout distinct from the parallel camera consensus.
            result['memoryBoard'] = stream.readout['board'] if stream.readout else None
            return result
