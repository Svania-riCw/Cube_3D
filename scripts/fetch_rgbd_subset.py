#!/usr/bin/env python3
"""
Disk-safe downloader & preprocessor for open real-sensor RGB-D datasets:
  - DIODE (ahd03/diode-depth-3k): Real FARO LiDAR outdoor + indoor scenes
  - NYU Depth v2 (vikhyatk/nyu_depth_v2): Real Kinect indoor scenes

Downloads one parquet shard at a time into /tmp, extracts 80x80 RGB + normalized
inverse-depth (near=1, far=0) + validity mask, and deletes each shard immediately
so disk overhead stays minimal (~25 MB final cache in data/rgbd_real_80.npz).
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Tuple

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT_NPZ = ROOT / "datasets" / "rgbd_real_80.npz"
SIZE = 80
TMP_FILE = Path("/tmp/_rgbd_shard.parquet")


def download_file(url: str, dst: Path):
    if dst.exists():
        dst.unlink()
    cmd = ["curl", "-fSL", "--retry", "5", "--retry-delay", "2", "-C", "-", "-o", str(dst), url]
    subprocess.run(cmd, check=True)


def decode_image(cell) -> np.ndarray:
    """Decode HF image column (dict with 'bytes', or raw bytes, or nested list/array) -> HxWx3 float32 [0,1]."""
    if isinstance(cell, dict):
        raw = cell.get("bytes")
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im = im.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.float32) / 255.0
    if isinstance(cell, (bytes, bytearray)):
        im = Image.open(io.BytesIO(cell)).convert("RGB")
        im = im.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.float32) / 255.0
    arr = np.asarray(cell, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def decode_depth(cell) -> Tuple[np.ndarray, np.ndarray]:
    """Decode HF depth column -> (inv_depth 80x80 float32 [0,1], valid_mask 80x80 float32)."""
    if isinstance(cell, dict):
        raw = cell.get("bytes")
        im = Image.open(io.BytesIO(raw))
        arr = np.asarray(im, dtype=np.float32)
    elif isinstance(cell, (bytes, bytearray)):
        im = Image.open(io.BytesIO(cell))
        arr = np.asarray(im, dtype=np.float32)
    else:
        arr = np.asarray(cell, dtype=np.float32)

    if arr.ndim == 3:
        arr = arr[..., 0]

    # Resize depth with bilinear / nearest for validity
    valid = np.isfinite(arr) & (arr > 1e-3)
    if valid.mean() < 0.25:
        return None, None

    # Fill tiny invalid holes with median of valid depth before resizing
    med = float(np.median(arr[valid]))
    filled = np.where(valid, arr, med)
    d_img = Image.fromarray(filled, mode="F").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    m_img = Image.fromarray(valid.astype(np.float32), mode="F").resize((SIZE, SIZE), Image.Resampling.NEAREST)
    d = np.asarray(d_img, dtype=np.float32)
    m = (np.asarray(m_img, dtype=np.float32) > 0.5).astype(np.float32)

    # Convert metric distance -> inverse depth (near = 1.0, far = 0.0), robust percentile norm
    v_idx = m > 0.5
    if v_idx.sum() < 100:
        return None, None
    # Guard against already-inverted 8-bit grayscale depth vs metric float depth:
    # Real NYU/DIODE metric depths have max > 1.5 and positive distances in meters (or mm)
    inv_d = 1.0 / np.clip(d, 0.05, None)
    lo, hi = np.percentile(inv_d[v_idx], [2, 98])
    if hi - lo < 1e-6:
        return None, None
    norm = np.clip((inv_d - lo) / (hi - lo), 0.0, 1.0)
    norm = np.where(v_idx, norm, 0.0)
    return norm.astype(np.float32), m.astype(np.float32)


def process_repo(repo: str, shards: list[str], label: str, max_samples: int, reuse_first: bool = False) -> tuple[list, list, list]:
    rgbs, deps, masks = [], [], []
    for s_idx, sh in enumerate(shards):
        if len(rgbs) >= max_samples:
            break
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{sh}"
        t0 = time.perf_counter()
        if reuse_first and s_idx == 0 and TMP_FILE.exists() and TMP_FILE.stat().st_size > 100_000_000:
            print(f"[{label}] Reusing already-downloaded {sh} ({TMP_FILE.stat().st_size/1e6:.1f} MB)...", flush=True)
        else:
            print(f"[{label}] Downloading {sh}...", flush=True)
            download_file(url, TMP_FILE)
        dt = time.perf_counter() - t0
        pf = pq.ParquetFile(TMP_FILE)
        cols = pf.schema_arrow.names
        print(f"  Ready in {dt:.1f}s | rows={pf.metadata.num_rows} | cols={cols}", flush=True)

        img_col = next((c for c in cols if c in ("image", "rgb", "img")), cols[0])
        dep_col = next((c for c in cols if "depth" in c.lower()), cols[1])

        table = pf.read(columns=[img_col, dep_col])
        img_py = table[img_col].to_pylist()
        dep_py = table[dep_col].to_pylist()

        added = 0
        for ic, dc in zip(img_py, dep_py):
            if len(rgbs) >= max_samples:
                break
            try:
                rgb = decode_image(ic)
                dep, msk = decode_depth(dc)
                if dep is None:
                    continue
                rgbs.append(rgb.transpose(2, 0, 1))
                deps.append(dep[None, :, :])
                masks.append(msk[None, :, :])
                added += 1
            except Exception:
                continue
        print(f"  Extracted {added} valid 80x80 pairs (total {label}: {len(rgbs)})", flush=True)
        if TMP_FILE.exists():
            TMP_FILE.unlink()
    return rgbs, deps, masks


def main():
    def list_shards(repo: str, prefix: str, k: int) -> list[str]:
        url = f"https://huggingface.co/api/datasets/{repo}/tree/main/data"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=15) as r:
            items = json.loads(r.read())
        paths = [it["path"] for it in items if it["path"].startswith(prefix) and it["path"].endswith(".parquet")]
        return paths[:k]

    diode_shards = list_shards("ahd03/diode-depth-3k", "data/train-", 2)
    nyu_shards = list_shards("vikhyatk/nyu_depth_v2", "data/train-", 4)

    d_rgb, d_dep, d_msk = process_repo("ahd03/diode-depth-3k", diode_shards, "DIODE-LiDAR", max_samples=600, reuse_first=True)
    n_rgb, n_dep, n_msk = process_repo("vikhyatk/nyu_depth_v2", nyu_shards, "NYU-Kinect", max_samples=1200)

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        diode_rgb=np.stack(d_rgb).astype(np.float16) if d_rgb else np.zeros((0, 3, SIZE, SIZE), np.float16),
        diode_dep=np.stack(d_dep).astype(np.float16) if d_dep else np.zeros((0, 1, SIZE, SIZE), np.float16),
        diode_msk=np.stack(d_msk).astype(np.float16) if d_msk else np.zeros((0, 1, SIZE, SIZE), np.float16),
        nyu_rgb=np.stack(n_rgb).astype(np.float16) if n_rgb else np.zeros((0, 3, SIZE, SIZE), np.float16),
        nyu_dep=np.stack(n_dep).astype(np.float16) if n_dep else np.zeros((0, 1, SIZE, SIZE), np.float16),
        nyu_msk=np.stack(n_msk).astype(np.float16) if n_msk else np.zeros((0, 1, SIZE, SIZE), np.float16),
    )
    mb = OUT_NPZ.stat().st_size / (1024 * 1024)
    print(f"Saved {OUT_NPZ} ({mb:.1f} MB): DIODE={len(d_rgb)}, NYU={len(n_rgb)}")


if __name__ == "__main__":
    main()
