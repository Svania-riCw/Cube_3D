#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local HTTP server for the end-to-end Web 3D Rubik's Cube Solver."""

import json
import os
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from cube_model import (
    SOLVED_STATE,
    apply_moves,
    generate_scramble,
    validate_and_solve,
)
from cv_engine import CameraScanner
from lbl_solver import solve_lbl
from orientation_solver import solve_face_orientations

WEB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'web'))


class CubeHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, handler_class, scanner):
        self.scanner = scanner
        super().__init__(server_address, handler_class)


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
            while True:
                frame = frame_getter()
                if frame is None:
                    time.sleep(0.08)
                    continue
                self.wfile.write(b'--frame\r\n')
                self.wfile.write(b'Content-Type: image/jpeg\r\n')
                self.wfile.write(f'Content-Length: {len(frame)}\r\n\r\n'.encode('ascii'))
                self.wfile.write(frame)
                self.wfile.write(b'\r\n')
                self.wfile.flush()
                time.sleep(0.04)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == '/api/video_feed':
            self._stream_mjpeg(self.server.scanner.get_jpeg_frame)
            return

        if path == '/api/warped_feed':
            self._stream_mjpeg(self.server.scanner.get_warped_jpeg)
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
            self._send_json({'ok': True, 'solved_state': SOLVED_STATE})
            return

        if path == '/':
            self.path = '/index.html'
        return super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        scanner = self.server.scanner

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

        if path == '/api/global_color_optimize':
            # Physics-guided dual-pass selection: evaluate both raw CIE Lab and
            # neutral-white-balanced CIE Lab with 6x9 Hungarian + 4^6 orientation CSP,
            # automatically picking the pass that yields a physically solvable cube!
            res_raw = scanner.run_global_color_optimization(use_white_balance=False)
            res_wb = scanner.run_global_color_optimization(use_white_balance=True)

            if not res_raw.get('ok'):
                self._send_json(res_raw)
                return

            align_raw = solve_face_orientations(res_raw['state'])
            align_wb = solve_face_orientations(res_wb['state']) if res_wb.get('ok') else {'ok': False}

            if align_wb.get('ok') and not align_raw.get('ok'):
                chosen, chosen_align = res_wb, align_wb
                chosen['used_white_balance'] = True
            elif align_raw.get('ok') and not align_wb.get('ok'):
                chosen, chosen_align = res_raw, align_raw
                chosen['used_white_balance'] = False
            elif align_wb.get('ok') and align_raw.get('ok'):
                # Both physically valid: prefer lower CIEDE2000 cost
                if res_wb['global_total_de'] < res_raw['global_total_de']:
                    chosen, chosen_align = res_wb, align_wb
                    chosen['used_white_balance'] = True
                else:
                    chosen, chosen_align = res_raw, align_raw
                    chosen['used_white_balance'] = False
            else:
                chosen, chosen_align = res_raw, align_raw
                chosen['used_white_balance'] = False

            chosen['orientation_alignment'] = chosen_align
            if chosen_align.get('ok'):
                chosen['state'] = chosen_align['state']
                if chosen_align.get('changed_faces'):
                    scanner.rotate_captured_textures(chosen_align.get('rotations', {}))
            chosen['texture_version'] = scanner.texture_version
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

        self._send_json({'ok': False, 'error': f'Unknown endpoint: {path}'}, HTTPStatus.NOT_FOUND)


def run_server(host='127.0.0.1', port=8765, camera_index=0, autostart_camera=True):
    scanner = CameraScanner(camera_index=camera_index)
    if autostart_camera:
        scanner.start()

    server = CubeHTTPServer((host, port), CubeRequestHandler, scanner)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        scanner.stop()
        server.server_close()
