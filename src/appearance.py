"""从 Part3 ROI 图像计算"相对中性参考脸的外观变化"分数（Part5 外观基线）。

对每段长视频、每个 ROI：
- 以该序列所有帧的逐像素中值作为中性参考（median face）
- 每帧分数 = mean(|I_t - ref|)（灰度的平均绝对差）
- 另存 mouth/brow 的 p95 差异，作为局部运动强度
输出每段一个 npz，供 evaluate_appearance.py 使用。
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(r"D:\DS_Workspace\part5")
ROI_DIR = ROOT / "data" / "roi" / "spotting"
OUT_DIR = ROOT / "data" / "appearance"
LABELS = ROOT / "data" / "labels"
ROIS = ["left_brow_eye", "right_brow_eye", "nose", "mouth"]


def process_sequence(seq: str) -> dict:
    seq_dir = ROI_DIR / seq
    frames = [json.loads(line) for line in (seq_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    frames.sort(key=lambda f: f["frame_idx"])
    result = {"seq": seq, "frame_idx": np.array([f["frame_idx"] for f in frames], dtype=np.int64),
              "jpg_name": np.array([f["jpg_name"] for f in frames])}
    for roi in ROIS:
        imgs = []
        for f in frames:
            p = seq_dir / roi / f"{f['frame_idx']:06d}.png"
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is None:
                im = np.zeros((67, 86), dtype=np.uint8)
            imgs.append(im)
        stack = np.stack(imgs).astype(np.float32)  # [T,H,W]
        ref = np.median(stack, axis=0)
        diff = np.abs(stack - ref)
        result[f"{roi}_mean"] = diff.mean(axis=(1, 2)).astype(np.float32)
        result[f"{roi}_p95"] = np.percentile(diff, 95, axis=(1, 2)).astype(np.float32)
    return result


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(LABELS / "long_events.csv")
    seq_ids = sorted([p.name for p in ROI_DIR.iterdir() if p.is_dir()])
    print("sequences:", len(seq_ids), flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        futures = {ex.submit(process_sequence, seq): seq for seq in seq_ids}
        for i, fut in enumerate(as_completed(futures), 1):
            seq = futures[fut]
            try:
                results[seq] = fut.result()
                print(f"[{i}/{len(seq_ids)}] {seq} done", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[{i}/{len(seq_ids)}] {seq} FAILED: {exc}", flush=True)
    # 保存
    for seq, r in results.items():
        ev = events[events.sequence_id == seq]
        jpg2idx = {str(j): i for i, j in enumerate(r["jpg_name"])}
        micro, macro = [], []
        for _, e in ev.iterrows():
            a = jpg2idx.get(f"{int(round(float(e.onset_jpg)))}.jpg")
            b = jpg2idx.get(f"{int(round(float(e.offset_jpg)))}.jpg")
            if a is None or b is None or b <= a:
                continue
            (micro if e.event_type == "micro" else macro).append((a, b))
        y = np.zeros(len(r["frame_idx"]), dtype=np.int64)
        for a, b in macro:
            y[a:b + 1] = 2
        for a, b in micro:
            y[a:b + 1] = 1
        r["y"] = y
        r["micro_intervals"] = np.array(micro, dtype=np.int64).reshape(-1, 2)
        r["macro_intervals"] = np.array(macro, dtype=np.int64).reshape(-1, 2)
        np.savez_compressed(OUT_DIR / f"{seq}.npz", **r)
    print("saved", len(results), "files to", OUT_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
