"""短片段 ROI 外观变化分数（与 appearance.py 同样的中值参考脸方法）。

输出 data/appearance_short/{sample_id}.npz，供 Part5 外观模型作为跨被试正样本。
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\DS_Workspace\part5")
ROI_DIR = ROOT / "data" / "roi" / "classification"
OUT_DIR = ROOT / "data" / "appearance_short"
ROIS = ["left_brow_eye", "right_brow_eye", "nose", "mouth"]


def process_sample(args):
    split, label_dir, sample = args
    seq_dir = ROI_DIR / split / label_dir / sample
    frames_path = seq_dir / "frames.jsonl"
    frames = [json.loads(l) for l in frames_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    frames.sort(key=lambda f: f["frame_idx"])
    result = {"seq": sample, "frame_idx": np.array([f["frame_idx"] for f in frames], dtype=np.int64),
              "jpg_name": np.array([f["jpg_name"] for f in frames])}
    for roi in ROIS:
        imgs = []
        for f in frames:
            p = seq_dir / roi / f"{f['frame_idx']:06d}.png"
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is None:
                im = np.zeros((67, 86), dtype=np.uint8)
            imgs.append(im)
        stack = np.stack(imgs).astype(np.float32)
        ref = np.median(stack, axis=0)
        diff = np.abs(stack - ref)
        result[f"{roi}_mean"] = diff.mean(axis=(1, 2)).astype(np.float32)
        result[f"{roi}_p95"] = np.percentile(diff, 95, axis=(1, 2)).astype(np.float32)
    return split, label_dir, sample, result


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    for split_dir in sorted([p for p in ROI_DIR.iterdir() if p.is_dir()]):
        for label_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()]):
            for sample_dir in sorted([p for p in label_dir.iterdir() if p.is_dir()]):
                if (sample_dir / "frames.jsonl").is_file():
                    tasks.append((split_dir.name, label_dir.name, sample_dir.name))
    print("samples:", len(tasks), flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        futures = [ex.submit(process_sample, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            split, label, sample, result = fut.result()
            result["split"] = split
            result["label"] = label
            result["y"] = np.ones(len(result["frame_idx"]), dtype=np.int64)
            np.savez_compressed(OUT_DIR / f"{sample}.npz", **result)
            if i % 100 == 0:
                print(f"[{i}/{len(tasks)}] done", flush=True)
    print("saved to", OUT_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
