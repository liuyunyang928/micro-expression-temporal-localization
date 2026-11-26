"""用 Part3 ROI 图像构造"相对中性参考脸的外观差分图"，作为 Part5 的输入。

对每段、每个 ROI：
- 参考 = 该段所有帧逐像素中值
- diff_map_t = |I_t - ref|，resize 到 32x32，uint8；缺失帧（无效 ROI）置 0
输出：
  data/diff_maps/long/{seq}.npz   maps [T,4,32,32], y, micro/macro intervals
  data/diff_maps/short/{sid}.npz  maps [T,4,32,32], y(全 1)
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
LONG_ROI = ROOT / "data" / "roi" / "spotting"
SHORT_ROI = ROOT / "data" / "roi" / "classification"
LONG_OUT = ROOT / "data" / "diff_maps" / "long"
SHORT_OUT = ROOT / "data" / "diff_maps" / "short"
LABELS = ROOT / "data" / "labels"
ROIS = ["left_brow_eye", "right_brow_eye", "nose", "mouth"]
ROI_SHAPES = {"left_brow_eye": (67, 86), "right_brow_eye": (67, 86), "nose": (63, 68), "mouth": (65, 124)}
SIZE = 32

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except Exception:
    pass


def make_maps(seq_dir: Path, frames: list) -> np.ndarray:
    """frames 按 frame_idx 排序；缺失 ROI 帧的 diff 置 0。"""
    out = []
    for roi in ROIS:
        shape = ROI_SHAPES[roi]
        imgs = []
        missing = []
        for f in frames:
            p = seq_dir / roi / f"{f['frame_idx']:06d}.png"
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is None:
                im = np.zeros(shape, dtype=np.uint8)
                missing.append(True)
            else:
                missing.append(False)
            imgs.append(im)
        imgs = np.stack(imgs).astype(np.float32)
        missing = np.array(missing, dtype=bool)
        ref = np.median(imgs[~missing] if (~missing).any() else imgs, axis=0)
        diff = np.abs(imgs - ref)
        diff[missing] = 0.0
        resized = np.stack([cv2.resize(d, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for d in diff])
        out.append(resized)
    maps = np.stack(out, axis=1)  # [T,4,32,32]
    return np.clip(maps, 0, 255).astype(np.uint8)


def process_long(seq: str) -> tuple:
    seq_dir = LONG_ROI / seq
    frames = [json.loads(l) for l in (seq_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    frames.sort(key=lambda f: f["frame_idx"])
    maps = make_maps(seq_dir, frames)
    events = pd.read_csv(LABELS / "long_events.csv")
    jpg2idx = {f["jpg_name"]: f["frame_idx"] for f in frames}
    micro, macro = [], []
    for _, e in events[events.sequence_id == seq].iterrows():
        a = jpg2idx.get(f"{int(round(float(e.onset_jpg)))}.jpg")
        b = jpg2idx.get(f"{int(round(float(e.offset_jpg)))}.jpg")
        if a is None or b is None or b <= a:
            continue
        (micro if e.event_type == "micro" else macro).append((a, b))
    y = np.zeros(len(frames), dtype=np.int64)
    for a, b in macro:
        y[a:b + 1] = 2
    for a, b in micro:
        y[a:b + 1] = 1
    return seq, {"maps": maps, "y": y,
                 "micro_intervals": np.array(micro, dtype=np.int64).reshape(-1, 2),
                 "macro_intervals": np.array(macro, dtype=np.int64).reshape(-1, 2),
                 "frame_idx": np.array([f["frame_idx"] for f in frames], dtype=np.int64)}


def process_short(args) -> tuple:
    split, label, sid = args
    seq_dir = SHORT_ROI / split / label / sid
    frames = [json.loads(l) for l in (seq_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    frames.sort(key=lambda f: f["frame_idx"])
    maps = make_maps(seq_dir, frames)
    return sid, {"maps": maps, "y": np.ones(len(frames), dtype=np.int64),
                 "frame_idx": np.array([f["frame_idx"] for f in frames], dtype=np.int64)}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    LONG_OUT.mkdir(parents=True, exist_ok=True)
    SHORT_OUT.mkdir(parents=True, exist_ok=True)
    if mode in ("all", "long"):
        long_seqs = sorted([p.name for p in LONG_ROI.iterdir() if p.is_dir()])
        print("long:", len(long_seqs), flush=True)
        with ProcessPoolExecutor(max_workers=5) as ex:
            futs = {ex.submit(process_long, s): s for s in long_seqs}
            for i, fut in enumerate(as_completed(futs), 1):
                seq, data = fut.result()
                np.savez_compressed(LONG_OUT / f"{seq}.npz", **data)
                print(f"long [{i}/{len(long_seqs)}] {seq}", flush=True)
    if mode in ("all", "short"):
        short_tasks = []
        for split_dir in sorted([p for p in SHORT_ROI.iterdir() if p.is_dir()]):
            for label_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()]):
                for sample_dir in sorted([p for p in label_dir.iterdir() if p.is_dir()]):
                    if (sample_dir / "frames.jsonl").is_file():
                        short_tasks.append((split_dir.name, label_dir.name, sample_dir.name))
        print("short:", len(short_tasks), flush=True)
        with ProcessPoolExecutor(max_workers=5) as ex:
            futs = {ex.submit(process_short, t): t for t in short_tasks}
            for i, fut in enumerate(as_completed(futs), 1):
                sid, data = fut.result()
                np.savez_compressed(SHORT_OUT / f"{sid}.npz", **data)
                if i % 100 == 0:
                    print(f"short [{i}/{len(short_tasks)}]", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
