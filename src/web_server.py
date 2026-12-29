#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local HTTP server for the end-to-end Web 3D Rubik's Cube Solver."""

import base64
import json
import os
import random
import secrets
import threading
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np

from cube_model import (
    FACE_ORDER,
    SOLVED_STATE,
    apply_moves,
    generate_scramble,
    validate_and_solve,
)
from cv_engine import CameraScanner
from joint_cube_solver import solve_cube_joint_map
from lbl_solver import solve_lbl
from orientation_solver import solve_face_orientations
from picture_cube_solver import (
    blind_solve_picture_cube,
    evaluate_prediction,
    load_face_set,
    reconstruct_solved_face_images,
)
from picture_relief import relief_urls
from supercube_model import (
    SupercubeState,
    generate_supercube_scramble,
    render_supercube_patches,
)

try:
    from neural_color_net import solve_neural_joint_map
except Exception:
    solve_neural_joint_map = None

WEB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'web'))


class CubeHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, handler_class, scanner):
        self.scanner = scanner
        self.picture_sim = None
        self.art_ready = threading.Event()
        self.art_ready.set()
        super().__init__(server_address, handler_class)


def _rgb_to_data_url(img_rgb: np.ndarray, quality: int = 86) -> str:
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ''
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode('ascii')


def _stitch_patches_6faces(patches: list, tile_size: int = 64) -> dict:
    out = {}
    for fi, f in enumerate(FACE_ORDER):
        canvas = np.zeros((tile_size * 3, tile_size * 3, 3), dtype=np.uint8)
        for cell in range(9):
            r, c = cell // 3, cell % 3
            p = cv2.resize(patches[fi * 9 + cell], (tile_size, tile_size), interpolation=cv2.INTER_AREA)
            canvas[r * tile_size:(r + 1) * tile_size, c * tile_size:(c + 1) * tile_size] = p
        out[f] = _rgb_to_data_url(canvas, quality=84)
    return out


class CubeRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def log_message(self, format, *args):
        # Keep terminal clean; only log errors if needed
        pass

    def _send_json(self, data, status=HTTPStatus.OK):
        body = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get('Content-Length', '0') or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode('utf-8'))

    def _stream_mjpeg(self, frame_getter):
        self.send_response(HTTPStatus.OK)
        self.send_header('Age', '0')
        self.send_header('Cache-Control', 'no-cache, private')
        self.send_header('Pragma', 'no-cache')
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.end_headers()

        try:
            last_sent = None
            while self.server.scanner._running:
                frame = frame_getter()
                if frame is None or frame is last_sent:
                    time.sleep(0.025)
                    continue
                last_sent = frame
                self.wfile.write(b'--frame\r\n')
                self.wfile.write(b'Content-Type: image/jpeg\r\n')
                self.wfile.write(f'Content-Length: {len(frame)}\r\n\r\n'.encode('ascii'))
                self.wfile.write(frame)
                self.wfile.write(b'\r\n')
                self.wfile.flush()
                time.sleep(0.035)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _cube_film(self, path):
        name = os.path.basename(path)
        filename = os.path.join(os.path.dirname(WEB_DIR), 'demo', name)
        if not os.path.isfile(filename):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        with open(filename, 'rb') as film:
            size = os.fstat(film.fileno()).st_size
            start, end = 0, size - 1
            requested = self.headers.get('Range', '')
            partial = requested.startswith('bytes=') and ',' not in requested
            if partial:
                try:
                    first, last = requested[6:].split('-')
                    if first:
                        start = int(first)
                        if last:
                            end = min(end, int(last))
                    else:
                        start = max(0, size - int(last))
                    if not 0 <= start <= end:
                        raise ValueError
                except ValueError:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header('Content-Range', f'bytes */{size}')
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
            self.send_response(HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK)
            self.send_header('Content-Type', 'video/' + name.split('.')[-1])
            self.send_header('Accept-Ranges', 'bytes')
            if partial:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            remaining = end - start + 1
            self.send_header('Content-Length', str(remaining))
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            if self.command == 'HEAD':
                return
            film.seek(start)
            try:
                while remaining:
                    data = film.read(min(remaining, 256 * 1024))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_HEAD(self):
        path = urlparse(self.path).path
        if path in ('/cube/CUBE.mp4', '/cube/CUBE.webm'):
            return self._cube_film(path)
        return super().do_HEAD()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ('/cube/CUBE.mp4', '/cube/CUBE.webm'):
            return self._cube_film(path)

        if path.startswith('/cube/3d/'):
            # Only serve the bundled site meshes. Model identifiers are alphanumeric.
            name = path[len('/cube/3d/'):]
            if not (name.endswith('.glb') and name[:-4].isascii() and name[:-4].isalnum()):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            filename = os.path.join(os.path.dirname(WEB_DIR), 'demo', 'CUBE_3D', name)
            if not os.path.isfile(filename):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            with open(filename, 'rb') as model:
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'model/gltf-binary')
                self.send_header('Content-Length', str(os.fstat(model.fileno()).st_size))
                self.send_header('Cache-Control', 'private, max-age=600')
                self.end_headers()
                try:
                    self.copyfile(model, self.wfile)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            return

        if path in ('/cube', '/cube/'):
            # Keep the interactive exhibit and the existing scanner API on one origin.
            filename = os.path.join(os.path.dirname(WEB_DIR), 'demo', 'CUBE_Live.html')
            if not os.path.isfile(filename):
                filename = os.path.join(os.path.dirname(WEB_DIR), 'demo', 'CUBE.html')
            if not os.path.isfile(filename):
                self.send_error(HTTPStatus.NOT_FOUND, 'Build the CUBE exhibit first')
                return
            with open(filename, 'rb') as page:
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(os.fstat(page.fileno()).st_size))
                self.send_header('Cache-Control', 'no-cache')
                self.end_headers()
                try:
                    self.copyfile(page, self.wfile)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            return

        if path == '/api/video_feed':
            self._stream_mjpeg(self.server.scanner.get_jpeg_frame)
            return

        if path == '/api/warped_feed':
            self._stream_mjpeg(self.server.scanner.get_warped_jpeg)
            return

        if path == '/api/warped_latest.jpg':
            jpg = self.server.scanner.get_warped_jpeg()
            if jpg is None:
                self.send_error(HTTPStatus.NOT_FOUND, 'No warped frame yet')
                return
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(jpg)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(jpg)
            return

        if path == '/api/rpca_latest.jpg':
            jpg = self.server.scanner.get_rpca_jpeg()
            if jpg is None:
                self.send_error(HTTPStatus.NOT_FOUND, 'No RPCA decomposition yet')
                return
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(jpg)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(jpg)
            return

        if path.startswith('/api/textures/') and path.endswith('.jpg'):
            face = path[len('/api/textures/'):-4].upper()
            tex_bytes = self.server.scanner.get_face_texture_jpeg(face)
            if tex_bytes is None:
                self.send_error(HTTPStatus.NOT_FOUND, 'Texture not captured yet')
                return
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(tex_bytes)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(tex_bytes)
            return

        if path == '/api/status':
            self._send_json(self.server.scanner.get_status())
            return

        if path == '/api/health':
            self._send_json({'ok': True, 'solved_state': SOLVED_STATE,
                             'spatial': getattr(self.server, 'spatial', None) is not None})
            return

        if path == '/':
            self.path = '/index.html'
        return super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        scanner = self.server.scanner
        if path.startswith('/api/vlm/'):
            spatial = getattr(self.server, 'spatial', None)
            if spatial is None:
                self._send_json({'error': '当前服务未启用 VLM。'}, HTTPStatus.NOT_FOUND)
                return
            if (self.headers.get('X-Cube-View') != 'spatial' or
                    self.headers.get('Sec-Fetch-Site', 'same-origin') != 'same-origin'):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 <= size <= 512 * 1024:
                    raise ValueError()
                result = spatial.handle(path.split('/')[-1], self.headers.get('X-Session', ''),
                                        self.rfile.read(size))
            except ValueError:
                self._send_json({'error': '无法读取相机画面。'}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json(result)
            return

        try:
            payload = self._read_json()
        except Exception:
            self._send_json({'ok': False, 'error': 'Invalid JSON payload'}, HTTPStatus.BAD_REQUEST)
            return

        if path == '/api/camera/start':
            scanner.start()
            time.sleep(0.25)
            self._send_json(scanner.get_status())
            return

        if path == '/api/camera/stop':
            scanner.stop()
            self._send_json(scanner.get_status())
            return

        if path == '/api/capture':
            self._send_json(scanner.capture_face())
            return

        if path == '/api/capture_triface':
            self._send_json(scanner.capture_triface())
            return

        if path == '/api/autoscan/toggle':
            enabled = bool(payload.get('enabled', False))
            self._send_json(scanner.set_auto_scan(enabled))
            return

        if path == '/api/autoscan/reset':
            self._send_json(scanner.reset_scan_session())
            return

        if path == '/api/detector/mode':
            mode = payload.get('mode', 'yolo')
            self._send_json(scanner.set_detector_mode(mode))
            return

        if path == '/api/ar/start':
            base_state = payload.get('base_state', '')
            moves = payload.get('moves', [])
            step_index = int(payload.get('step_index', 0))
            self._send_json(scanner.start_ar_guide(base_state, moves, step_index))
            return

        if path == '/api/ar/sync':
            step_index = int(payload.get('step_index', 0))
            self._send_json(scanner.sync_ar_step(step_index))
            return

        if path == '/api/ar/stop':
            self._send_json(scanner.stop_ar_guide())
            return

        if path == '/api/coach/start':
            base_state = payload.get('base_state', '')
            moves = payload.get('moves', [])
            step_index = int(payload.get('step_index', 0))
            method = payload.get('method', 'lbl')
            stages = payload.get('stages', [])
            self._send_json(scanner.start_coach(base_state, moves, step_index=step_index, solver_method=method, stages=stages))
            return

        if path == '/api/coach/sync':
            base_state = payload.get('base_state', '')
            moves = payload.get('moves', None)
            step_index = int(payload.get('step_index', 0))
            method = payload.get('method', None)
            stages = payload.get('stages', None)
            self._send_json(scanner.sync_coach(base_state, moves, step_index, solver_method=method, stages=stages))
            return

        if path == '/api/coach/stop':
            self._send_json(scanner.stop_coach())
            return

        if path == '/api/live_track/start':
            state = payload.get('state', '')
            self._send_json(scanner.start_live_track(state))
            return

        if path == '/api/live_track/sync':
            state = payload.get('state', '')
            self._send_json(scanner.sync_live_track(state))
            return

        if path == '/api/live_track/stop':
            self._send_json(scanner.stop_live_track())
            return

        if path == '/api/tta/reset':
            self._send_json(scanner.reset_tta())
            return

        if path == '/api/global_color_optimize':
            # Dual-Path Joint MAP Solver:
            #   1. Primary: ConvNeXt-Tiny 3x3 RoIAlign NLL (-log_softmax) + 6x9 Hungarian + ECC + 4^6 CSP
            #   2. Fallback: Self-Calibrating CIE Lab + White-Patch + 6x9 Hungarian + ECC + 4^6 CSP
            raw_copy = scanner.get_raw_bgr_snapshot()
            logits_copy = scanner.get_neural_logits_snapshot()
            embeds_copy = scanner.get_neural_embeds_snapshot()

            chosen = None
            if solve_neural_joint_map is not None and len(logits_copy) == 6:
                n_res = solve_neural_joint_map(logits_copy, time_budget_s=0.45)
                if n_res.get('ok') and n_res.get('orientation_alignment', {}).get('ok'):
                    n_res['color_model'] = 'convnext_roi_map'
                    chosen = n_res

            if chosen is None:
                chosen = solve_cube_joint_map(raw_copy, time_budget_s=0.55)
            if not chosen.get('ok'):
                self._send_json(chosen)
                return

            chosen_align = chosen.get('orientation_alignment', {})
            if chosen_align.get('ok'):
                scanner.set_suspect_face(None)
                if chosen_align.get('changed_faces'):
                    scanner.rotate_captured_textures(chosen_align.get('rotations', {}))
                # Pillar 2b: Multi-View Photometric Gain Compensation across all 6 Albedo textures
                gain_stats = scanner.apply_multiview_gain_compensation(chosen['state'])
                chosen['gain_stats'] = gain_stats
                # Pillar 3: Zero-annotation Group-Theory Self-Supervised TTA online update!
                tta_ok = False
                if len(embeds_copy) == 6:
                    tta_ok = scanner.adapt_tta_from_verified_cube(
                        embeds_copy, chosen['state'], chosen_align.get('rotations')
                    )
                chosen['tta_adapted'] = tta_ok
            else:
                scanner.set_suspect_face(chosen.get('suspect_face'))

            chosen['texture_version'] = scanner.texture_version
            chosen['captured_textures'] = sorted(scanner.face_textures_jpeg.keys())
            self._send_json(chosen)
            return

        if path == '/api/align_orientations':
            state = payload.get('state', '')
            self._send_json(solve_face_orientations(state))
            return

        if path == '/api/calibrate/start':
            self._send_json(scanner.start_calibration())
            return

        if path == '/api/calibrate/sample':
            self._send_json(scanner.sample_calibration())
            return

        if path == '/api/calibrate/cancel':
            self._send_json(scanner.cancel_calibration())
            return

        if path == '/api/calibrate/reset':
            self._send_json(scanner.reset_calibration())
            return

        if path == '/api/solve':
            state = payload.get('state', '')
            method = payload.get('method', 'lbl')

            def _do_solve(s):
                if method == 'kociemba':
                    r = validate_and_solve(s)
                    r['method'] = 'kociemba'
                    r['stages'] = []
                    return r
                return solve_lbl(s)

            res = _do_solve(state)
            # If 6x9 counts are valid but current face rotations are unsolvable,
            # automatically search 4^6 face rotations via CSP + Rubik's Group Theory!
            if not res.get('ok') and isinstance(state, str) and len(state) == 54:
                counts = res.get('color_counts', {})
                if counts and all(counts.get(f) == 9 for f in 'URFDLB'):
                    align = solve_face_orientations(state)
                    if align.get('ok'):
                        if align.get('changed_faces'):
                            scanner.rotate_captured_textures(align.get('rotations', {}))
                        res = _do_solve(align['state'])
                        res['auto_aligned'] = True
                        res['aligned_state'] = align['state']
                        res['aligned_rotations'] = align['rotations']
                        res['changed_faces'] = align['changed_faces']
                        res['num_valid_candidates'] = align['num_valid_candidates']
                        res['checked_nodes'] = align['checked_nodes']
                        res['texture_version'] = scanner.texture_version
            self._send_json(res)
            return

        if path == '/api/scramble':
            length = int(payload.get('length', 20))
            length = max(5, min(30, length))
            state, moves = generate_scramble(length)
            self._send_json({'ok': True, 'state': state, 'moves': moves})
            return

        if path == '/api/apply_moves':
            state = payload.get('state', SOLVED_STATE)
            moves = payload.get('moves', [])
            try:
                next_state = apply_moves(state, moves)
                self._send_json({'ok': True, 'state': next_state})
            except Exception as exc:
                self._send_json({'ok': False, 'error': str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if path == '/api/picture_cube/scramble':
            dataset = str(payload.get('dataset', 'art')).strip().lower()
            if dataset not in ('art', 'photo', 'edo'):
                dataset = 'art'
            length = max(6, min(30, int(payload.get('length', 20))))
            bezel_px = max(0, min(8, int(payload.get('bezel_px', 0))))
            lighting_jitter = bool(payload.get('lighting_jitter', False))

            asset_dir = os.path.join(WEB_DIR, 'assets', 'picture_cube', dataset)
            try:
                tile_size = 384 if dataset == 'edo' else 192
                faces = load_face_set(asset_dir, size=tile_size * 3)
            except Exception as exc:
                self._send_json({'ok': False, 'error': str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            gt_state, scr_moves = generate_supercube_scramble(length)
            patches = render_supercube_patches(faces, gt_state, tile_size=tile_size, bezel_px=bezel_px * tile_size // 96)
            if lighting_jitter:
                rng = random.Random()
                gains = [rng.uniform(0.84, 1.16) for _ in range(6)]
                bias = [rng.uniform(-14.0, 14.0) for _ in range(6)]
                tints = [np.array([rng.uniform(0.93, 1.07) for _ in range(3)], dtype=np.float32) for _ in range(6)]
                jittered = []
                for slot, p in enumerate(patches):
                    fi = slot // 9
                    arr = p.astype(np.float32) * gains[fi] * tints[fi] + bias[fi]
                    jittered.append(np.clip(arr, 0, 255).astype(np.uint8))
                patches = jittered

            session_id = secrets.token_hex(12)
            self.server.picture_sim = {
                'id': session_id,
                'dataset': dataset,
                'bezel_px': bezel_px,
                'lighting_jitter': lighting_jitter,
                'gt_state': gt_state,
                'scramble_moves': scr_moves,
                'patches': patches,
            }

            face_urls = {f: f'/assets/picture_cube/{dataset}/{f}.jpg' for f in FACE_ORDER}
            self._send_json({
                'ok': True,
                'dataset': dataset,
                'bezel_px': bezel_px,
                'lighting_jitter': lighting_jitter,
                'scramble_moves': scr_moves,
                'face_urls': face_urls,
                'session_id': session_id,
                'scrambled_faces_b64': _stitch_patches_6faces(patches, tile_size=56),
            })
            return

        if path == '/api/picture_cube/blind_solve':
            sim = self.server.picture_sim
            if sim is None:
                self._send_json({'ok': False, 'error': '请先点击「打乱图案魔方」生成仿真状态。'}, HTTPStatus.BAD_REQUEST)
                return

            if payload.get('session_id', sim['id']) != sim['id']:
                self._send_json({'ok': False, 'error': '另一页面已更新魔方，请重新打乱。'})
                return
            mode = str(payload.get('mode', 'li_mgc_semantic')).strip()
            if mode not in {'li_mgc_dino','li_mgc','li_mgc_semantic','li_mgc_deep_semantic',
                            'mgc_deep_semantic','deep_semantic','deep','mgc','mgc_semantic','l2'}:
                self._send_json({'ok': False, 'error': '未知求解模式'})
                return
            use_ecc = bool(payload.get('use_ecc', True))
            # Auto-fallback to li_mgc_semantic if deep_seam_scorer.pt is not yet trained
            if 'deep' in mode:
                ckpt_p = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'deep_seam_scorer.pt'))
                if not os.path.exists(ckpt_p):
                    mode = 'li_mgc_semantic'

            # Preserve the observations at native resolution. The solver sees
            # only reduced scrambled tiles, never the target or scramble moves.
            if mode == 'li_mgc_dino':
                self.server.art_ready.wait()
            tiles = sim['patches']
            obs = [cv2.resize(p,(96,96),interpolation=cv2.INTER_AREA) for p in tiles]
            fallback = ''
            try:
                res = blind_solve_picture_cube(obs, mode=mode, use_ecc=use_ecc)
            except (ImportError, OSError, RuntimeError) as exc:
                if mode != 'li_mgc_dino':
                    raise
                fallback = 'DINOv2 不可用，已切换到 LI-MGC'
                self.log_error('DINOv2 unavailable: %s', exc)
                res = blind_solve_picture_cube(obs, mode='li_mgc', use_ecc=use_ecc)
            from picture_exposure import correct_exposure
            recon = reconstruct_solved_face_images(correct_exposure(tiles,res.get('exposure')),res['inferred_state'])
            try:
                depths, depth_source = relief_urls(recon)
            except (ImportError, OSError, RuntimeError) as exc:
                self.log_error('Depth model unavailable: %s', exc)
                depths, depth_source = relief_urls(recon, allow_model=False)
            recon_b64 = {f: _rgb_to_data_url(img,quality=96) for f,img in recon.items()}
            ev = evaluate_prediction(sim['gt_state'], res['inferred_state'])
            self._send_json({
                'ok': res['ok'],
                'mode': res['mode'],
                'use_ecc': res['use_ecc'],
                'kociemba_string': res['kociemba_string'],
                'tile_ids': res['tile_ids'],
                'oris': res['oris'],
                'inferred_kc': res['inferred_kc'],
                'ecc_applied': res['ecc_applied'],
                'timings_ms': res['timings_ms'],
                'solve_result': res['solve_result'],
                'metrics': ev,
                'fallback': fallback,
                'height_maps': depths,
                'depth_source': depth_source,
                'reconstructed_faces_b64': recon_b64,
            })
            return

        self._send_json({'ok': False, 'error': f'Unknown endpoint: {path}'}, HTTPStatus.NOT_FOUND)


def run_server(host='127.0.0.1', port=8765, camera_index=0, autostart_camera=True, preload_art=False, on_ready=None, spatial=None):
    scanner = CameraScanner(camera_index=camera_index)
    if autostart_camera:
        scanner.start()

    server = CubeHTTPServer((host, port), CubeRequestHandler, scanner)
    server.spatial = spatial
    if preload_art:
        def preload():
            try:
                from picture_encoder import load_encoder
                from picture_center import load_scorer
                from picture_relief import _depth_model
                load_encoder()
                load_scorer()
                _depth_model()
                print('Art models ready', flush=True)
            except (ImportError, OSError, RuntimeError) as exc:
                print(f'Optional art model unavailable: {exc}', flush=True)
            finally:
                server.art_ready.set()
        server.art_ready.clear()
        threading.Thread(target=preload, daemon=True).start()
    try:
        if on_ready is not None:
            on_ready()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        scanner.stop()
        server.server_close()
