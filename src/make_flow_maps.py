"""用 ROI 图像计算 Farneback 光流图（mag/fx/fy），替代 4 号标量统计特征。

输出 data/flow_maps/{long,short}/{id}.npz：
  mag/fx/fy: [T,4,32,32] uint8（缩放：mag∈[0,8]，fx/fy∈[-4,4]）
  frame_idx
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\DS_Workspace\part5")
ROIS = ["left_brow_eye", "right_brow_eye", "nose", "mouth"]
SIZE = 32

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except Exception:
    pass


def load_gray(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return im


ROI_SHAPES = {"left_brow_eye": (67, 86), "right_brow_eye": (67, 86), "nose": (63, 68), "mouth": (65, 124)}


def make_flow(seq_dir: Path, frames: list) -> dict:
    T = len(frames)
    mags = np.zeros((T, 4, SIZE, SIZE), dtype=np.uint8)
    fxs = np.zeros_like(mags)
    fys = np.zeros_like(mags)
    for r, roi in enumerate(ROIS):
        raw = [load_gray(seq_dir / roi / f"{f['frame_idx']:06d}.png") for f in frames]
        valid = [im is not None for im in raw]
        shape = next((im.shape for im in raw if im is not None), ROI_SHAPES[roi])
        imgs = []
        last = np.zeros(shape, dtype=np.uint8)
        for i, im in enumerate(raw):
            if im is None:
                imgs.append(last)
            else:
                last = im
                imgs.append(im)
        imgs = [cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA) for im in imgs]
        for i in range(1, T):
            if not valid[i] or not valid[i - 1]:
                continue
            flow = cv2.calcOpticalFlowFarneback(imgs[i - 1], imgs[i], None, 0.5, 3, 15, 3, 5, 1.2, 0)
            fx = flow[..., 0]; fy = flow[..., 1]
            mag = np.sqrt(fx * fx + fy * fy)
            mag_small = cv2.resize(mag, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            fx_small = cv2.resize(fx, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            fy_small = cv2.resize(fy, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            mags[i, r] = np.clip(mag_small / 8.0 * 255.0, 0, 255).astype(np.uint8)
            fxs[i, r] = np.clip((np.clip(fx_small, -4, 4) + 4) / 8.0 * 255.0, 0, 255).astype(np.uint8)
            fys[i, r] = np.clip((np.clip(fy_small, -4, 4) + 4) / 8.0 * 255.0, 0, 255).astype(np.uint8)
    return {"mag": mags, "fx": fxs, "fy": fys,
            "frame_idx": np.array([f["frame_idx"] for f in frames], dtype=np.int64)}


def process_long(seq: str) -> tuple:
    seq_dir = ROOT / "data" / "roi" / "spotting" / seq
    frames = [json.loads(l) for l in (seq_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    frames.sort(key=lambda f: f["frame_idx"])
    return seq, make_flow(seq_dir, frames)


def process_short(args) -> tuple:
    split, label, sid = args
    seq_dir = ROOT / "data" / "roi" / "classification" / split / label / sid
    frames = [json.loads(l) for l in (seq_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    frames.sort(key=lambda f: f["frame_idx"])
    return sid, make_flow(seq_dir, frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["long", "short", "all"], nargs="?", default="all")
    args = parser.parse_args()
    long_out = ROOT / "data" / "flow_maps" / "long"
    short_out = ROOT / "data" / "flow_maps" / "short"
    long_out.mkdir(parents=True, exist_ok=True); short_out.mkdir(parents=True, exist_ok=True)
    if args.mode in ("long", "all"):
        seqs = sorted([p.name for p in (ROOT / "data" / "roi" / "spotting").iterdir() if p.is_dir()])
        print("long:", len(seqs), flush=True)
        with ProcessPoolExecutor(max_workers=5) as ex:
            futs = {ex.submit(process_long, s): s for s in seqs}
            for i, fut in enumerate(as_completed(futs), 1):
                sid, data = fut.result()
                np.savez_compressed(long_out / f"{sid}.npz", **data)
                print(f"long [{i}/{len(seqs)}] {sid}", flush=True)
    if args.mode in ("short", "all"):
        tasks = []
        base = ROOT / "data" / "roi" / "classification"
        for split_dir in sorted([p for p in base.iterdir() if p.is_dir()]):
            for label_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()]):
                for sample_dir in sorted([p for p in label_dir.iterdir() if p.is_dir()]):
                    if (sample_dir / "frames.jsonl").is_file():
                        tasks.append((split_dir.name, label_dir.name, sample_dir.name))
        print("short:", len(tasks), flush=True)
        with ProcessPoolExecutor(max_workers=5) as ex:
            futs = {ex.submit(process_short, t): t for t in tasks}
            for i, fut in enumerate(as_completed(futs), 1):
                sid, data = fut.result()
                np.savez_compressed(short_out / f"{sid}.npz", **data)
                if i % 100 == 0:
                    print(f"short [{i}/{len(tasks)}]", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()

