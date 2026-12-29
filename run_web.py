#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Entry point for the End-to-End Web 3D Rubik's Cube Solver."""

import argparse
import os
import sys
import threading
import webbrowser

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from web_server import run_server  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="End-to-End Web 3D Rubik's Cube Solver")
    parser.add_argument('--host', default='127.0.0.1', help='Host to bind (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=8765, help='Port to bind (default: 8765)')
    parser.add_argument('--camera', type=int, default=0, help='OpenCV camera index (default: 0)')
    parser.add_argument('--no-camera', action='store_true', help='Start without opening webcam immediately')
    parser.add_argument('--no-browser', action='store_true', help='Do not auto-open browser')
    parser.add_argument('--cube', action='store_true', help='Open the CUBE exhibition with the original recognition workspace')
    parser.add_argument('--vlm', action='store_true', help='Enable the optional loopback Qwen spatial camera')
    parser.add_argument('--preload-art', action='store_true', help='Prepare the two picture encoders and depth estimator in the background')
    args = parser.parse_args()
    spatial = None
    if args.vlm:
        if args.host not in ('localhost', '127.0.0.1'):
            parser.error('--vlm requires a loopback host')
        sys.path.append(os.path.join(ROOT_DIR, 'scripts'))
        from project_spatial import ProjectSpatial
        spatial = ProjectSpatial()

    url = f'http://{args.host}:{args.port}'
    if args.cube:
        url += '/cube'
    elif args.preload_art:
        url += '?art=1'
    def ready():
        print(f'Cube 3D Web Solver running at: {url}', flush=True)
        print('Press Ctrl+C to stop.')
        if not args.no_browser:
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()

    run_server(
        host=args.host,
        port=args.port,
        camera_index=args.camera,
        autostart_camera=not (args.no_camera or args.cube),
        preload_art=args.preload_art,
        on_ready=ready,
        spatial=spatial,
    )


if __name__ == '__main__':
    main()
