"""Private, loopback-only camera intake for paired cube recordings."""
import argparse
import errno
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import shutil
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
from track_cube_video import ROOT, ort
from stream_cube import Stream
from live_qwen import DirectStream, gpu
from live_spatial import SpatialStream, prepare as spatial_prepare
from live_trials import last_passed_state, save_trial, write_json

LIMIT = 96 * 1024**2
write_lock = threading.Lock()
detector_lock = threading.Lock()


sessions = {}
retries = {}
starts = {}
reviewer = ThreadPoolExecutor(max_workers=1)
GPU_ENGINES = ('direct', 'visual', 'memory')
neural_reader = None
recovery_reader = None


def inspect_frame(data, name, sequence=-1):
    rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if rgb is None or max(rgb.shape[:2]) > 1280:
        raise ValueError('Invalid frame')
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    with detector_lock:
        if name not in sessions:
            raise ValueError('Expired capture')
        stream=sessions[name]
        if sequence>=0:
            if sequence<=getattr(stream,'sequence',-1):
                return stream.status()
            stream.sequence=sequence
        state=stream.update(net,rgb)
        if state['target'] and getattr(stream, 'prompt_target', '') != state['target']:
            stream.prompts = getattr(stream, 'prompts', 0) + 1
            stream.prompt_target = state['target']
        state['faces']=[b['face'] for b in state['boxes']]
        return state


def review(path):
    # Revisit the original recording at full frame density after a slow link.
    stream = Stream()
    video = cv2.VideoCapture(str(path))
    try:
        for index in range(2100):
            ok,frame = video.read()
            if not ok:
                break
            scale = min(1., 720/max(frame.shape[:2]))
            frame = cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            state = stream.update(net,cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            if state['solution']:
                break
    finally:
        video.release()
    return stream.status()


def store_result(path, state):
    suffix = '.review.json' if state.get('engine')=='yolo-review' else '.scan.json'
    write_json(path.with_suffix(suffix), state)


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, status=200):
        html = isinstance(data, bytes)
        body = data if html else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', ('text/html' if html else 'application/json') + '; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Permissions-Policy', 'camera=(self), microphone=()')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; media-src 'self' blob:; frame-ancestors 'none'")
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        if self.path in ('/', '/check', '/start', '/finish'):
            super().log_message(fmt, *args)

    def do_GET(self):
        route = urlsplit(self.path).path
        if route == '/':
            return self.reply((ROOT/'web/live_capture.html').read_bytes())
        if route in ('/cube3d.js','/relief.js','/vendor/OrbitControls.js','/vendor/three.module.min.js'):
            path, mime = ROOT/'web'/route[1:], 'text/javascript'
        elif route == '/cubejs.js':
            path, mime = ROOT/'continuum/node_modules/cubejs/lib/cube.js','text/javascript'
        elif route == '/exhibit':
            path, mime = ROOT/'demo/CUBE_Live.html', 'text/html; charset=utf-8'
        elif re.fullmatch(r'/cube/3d/[A-Za-z0-9]+[.]glb',route):
            path, mime = ROOT/'demo/CUBE_3D'/Path(route).name, 'model/gltf-binary'
        elif route in ('/cube/CUBE.mp4','/cube/CUBE.webm'):
            path, mime = ROOT/'demo'/Path(route).name, 'video/'+route.split('.')[-1]
        else:
            return self.reply({},404)
        if not path.is_file():
            return self.reply({},404)
        with path.open('rb') as f:
            self.send_response(200)
            self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(os.fstat(f.fileno()).st_size))
            self.send_header('Cache-Control','no-cache')
            self.end_headers()
            try:
                shutil.copyfileobj(f,self.wfile)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_POST(self):
        if not hmac.compare_digest(self.headers.get('X-Cube-Key', '').encode(), key.encode()):
            return self.reply({'error': '连接码无效，请重新打开专属链接'}, 403)
        try:
            self.connection.settimeout(20)
            size = int(self.headers.get('Content-Length', '-1'))
            if not 0 <= size <= 8 * 1024**2:
                raise ValueError('分片过大')
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError('传输中断')
            if self.path == '/frame':
                return self.reply(inspect_frame(data,self.headers.get('X-Name',''), int(self.headers.get('X-Sequence','-1'))))
            if self.path == '/recording':
                name = self.headers.get('X-Name','')
                if not re.fullmatch(r'\d{8}-\d{6}-[0-9a-f]{10}-\d{2}-(spin|hold)\.(webm|mp4)', name):
                    raise ValueError
                path = folder/name
                if not path.is_file() or not path.with_suffix('.trial.json').is_file():
                    return self.reply({},404)
                with path.open('rb') as video:
                    self.send_response(200)
                    self.send_header('Content-Type','application/octet-stream')
                    self.send_header('Cache-Control','no-store')
                    self.send_header('Content-Length', str(os.fstat(video.fileno()).st_size))
                    self.end_headers()
                    shutil.copyfileobj(video, self.wfile)
                return
            if self.path == '/trials':
                return self.reply({'trials':[json.loads(p.read_text()) for p in sorted(folder.glob('*.trial.json'), reverse=True)]})
            if self.path == '/check':
                groups=[int(m[1]) for path in folder.iterdir()
                        if (m:=re.search(r'-(\d{2})-(?:spin|hold)\.(?:webm|mp4)$',path.name))]
                memory = gpu.enabled and (ROOT/'models/cube_vlm/handheld/memory.pt').is_file()
                spatial = all((ROOT/path).is_file() for path in ('.cube-local/cv3/qwen/model.safetensors.index.json',
                    'models/cube_vlm/spatial54/structured.pt','models/cube_vlm/spatial54/align.pt'))
                return self.reply({'ready':True,'retryStart':True,'lastPassed':last_passed_state(folder),'spatial':spatial,'preferSpatial':args.preload_spatial,'neural':neural_reader is not None,'recovery':recovery_reader is not None,'gpu':gpu.enabled,'memory':memory,'next':min(99,max(groups,default=0)+1)})
            if self.path == '/prepare':
                branch=self.headers.get('X-Engine','')
                if branch == 'spatial':
                    return self.reply({'ready':spatial_prepare()})
                if branch not in GPU_ENGINES:
                    raise ValueError
                gpu.prepare(branch)
                return self.reply({'ready':True})
            with write_lock:
                result = self.save(data)
            self.reply(result)
        except (BrokenPipeError, ConnectionResetError):
            return
        except RuntimeError:
            self.reply({'error': '模型暂不可用，请选择 YOLO 或稍后重试'},503)
        except (ValueError, cv2.error):
            self.reply({'error': '分片或会话无效，请保留本机备份'}, 400)
        except OSError:
            self.reply({'error': '服务器写入失败，请保留本机备份'}, 500)

    def save(self, data):
        if self.path == '/start':
            tag = self.headers.get('X-Tag', '')
            if not re.fullmatch(r'[0-9]{2}-(spin|hold)\.(webm|mp4)', tag):
                raise ValueError
            engine=self.headers.get('X-Engine','yolo')
            if engine not in (*GPU_ENGINES, 'yolo', 'spatial', 'neural', 'recovery'):
                raise ValueError
            if (engine=='neural' and neural_reader is None) or (engine=='recovery' and recovery_reader is None):
                raise RuntimeError
            if engine == 'spatial' and not spatial_prepare():
                raise RuntimeError
            # An acknowledgement may have been lost at the browser tunnel.
            # The same attempt must never allocate two recordings.
            attempt=self.headers.get('X-Start-Id','')
            if attempt:
                if not re.fullmatch(r'[0-9a-f]{32}',attempt):
                    raise ValueError
                if attempt in starts:
                    old_tag,old_engine,old_name=starts[attempt]
                    if (old_tag,old_engine)!=(tag,engine):
                        raise ValueError
                    return {'name':old_name}
            name = time.strftime('%Y%m%d-%H%M%S-') + secrets.token_hex(5) + '-' + tag
            (folder/(name + '.part')).touch(exist_ok=False)
            with detector_lock:
                expired = [n for n,stream in sessions.items() if time.monotonic()-stream.updated>600]
                for n in expired:
                    sessions.pop(n)
                    retries.pop(n,None)
                for token,(_,_,old_name) in list(starts.items()):
                    if old_name not in sessions:
                        del starts[token]
                sessions[name] = (RecoveryStream(recovery_reader) if engine=='recovery' else
                                  NeuralStream(neural_reader) if engine=='neural' else
                                  SpatialStream() if engine=='spatial' else
                                  DirectStream(engine) if engine in GPU_ENGINES else Stream())
                if attempt:
                    starts[attempt]=(tag,engine,name)
            return {'name': name}
        name = self.headers.get('X-Name', '')
        if not re.fullmatch(r'\d{8}-\d{6}-[0-9a-f]{10}-\d{2}-(spin|hold)\.(webm|mp4)', name):
            raise ValueError
        part = folder/(name + '.part')
        out = folder/name
        offset = int(self.headers.get('X-Offset', '-1'))
        if self.path == '/trial' and out.is_file() and out.with_suffix('.scan.json').exists():
            return {'trial':save_trial(out,data)}
        if self.path == '/finish' and offset > 0:
            if part.exists() and part.stat().st_size == offset:
                part.rename(out)
                print('Saved', name, offset, flush=True)
            if out.exists() and out.stat().st_size == offset:
                with detector_lock:
                    stream = sessions.get(name)
                    state = (stream.finish() if isinstance(stream,SpatialStream) else stream.status()) if stream else None
                    if state:
                        state['prompts']=getattr(stream,'prompts',0)
                if state:
                    state['engine']=getattr(stream,'branch','yolo')
                    store_result(out,state)
                return {'saved': name, 'scan':state}
        if self.path == '/review' and out.exists() and name in sessions:
            if name not in retries:
                retries[name] = reviewer.submit(review,out)
            task = retries[name]
            if not task.done():
                return {'pending': True}
            result = task.result()
            result['engine']='yolo-review'
            store_result(out,result)
            return {'pending':False,'scan':result}
        if self.path == '/chunk' and data and 0 <= offset <= LIMIT - len(data):
            with part.open('r+b') as f:
                length = f.seek(0, os.SEEK_END)
                if length == offset:
                    f.write(data)
                elif length == offset + len(data):
                    f.seek(offset)
                    if f.read() != data:
                        raise ValueError
                else:
                    raise ValueError
            return {'bytes': offset + len(data)}
        raise ValueError


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8877)
    parser.add_argument('--folder', type=Path, default=ROOT/'.cube-local/cv3/live')
    parser.add_argument('--preload-spatial', action='store_true', help='Warm up the CPU spatial model and select it by default')
    parser.add_argument('--preload-neural', action='store_true', help='Enable the camera-trained face reader on CPU')
    parser.add_argument('--preload-recovery',action='store_true',help='Enable the updated reader with face regrouping')
    parser.add_argument('--reuse-link', action='store_true', help='Keep the current private browser link on restart')
    parser.add_argument('--wait-for-port',type=int,default=0,help='Warm the models before waiting for the old server to exit')
    args = parser.parse_args()
    os.umask(0o077)
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = secrets.token_urlsafe(18)
    if args.reuse_link:
        key = (folder/'.url').read_text().strip().partition('#')[2]
        if not re.fullmatch(r'[a-zA-Z0-9_-]{24}', key):
            parser.error('Invalid private capture link')
    cv2.setNumThreads(1)
    if args.preload_neural or args.preload_recovery:
        from dense_camera import FaceReader, NeuralStream, RecoveryStream, WEIGHTS
        import torch
        torch.set_num_threads(1)
        if args.preload_recovery:
            recovery_reader=FaceReader([WEIGHTS.parent/'camera_v4'/f'face{i}.pt' for i in range(3)])
            recovery_reader.predict([np.zeros((96,96,3),np.uint8)])
    if args.preload_neural:
        neural_reader=FaceReader([WEIGHTS/'standard.pt',WEIGHTS/'strong.pt'])
        neural_reader.predict([np.zeros((96,96,3),np.uint8)])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    net = ort.InferenceSession(str(ROOT/'journey/data/pose.onnx'), options, providers=['CPUExecutionProvider'])
    deadline=time.monotonic()+args.wait_for_port
    waiting=False
    while True:
        try:
            server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
            break
        except OSError as exc:
            if exc.errno!=errno.EADDRINUSE or time.monotonic()>=deadline:
                raise
            if not waiting:
                print('Models ready, waiting for the capture port',flush=True)
                waiting=True
            time.sleep(.2)
    (folder/'.url').write_text(f'http://127.0.0.1:{args.port}/#{key}\n')
    if args.preload_spatial:
        spatial_prepare()
    print('Camera intake ready. Private link in', folder/'.url', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
