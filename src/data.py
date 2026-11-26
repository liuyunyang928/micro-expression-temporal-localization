"""Part 5 数据加载：Part 4 固定 ROI 光流特征 + CASME3 Part A 标签。

- 长序列（spotting）：26 段，帧级标签 background/micro/macro
- 短片段（classification）：697 段（onset..offset 精确裁剪），全部帧为 micro，
  用于跨被试预训练/增加正样本。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(r"D:\DS_Workspace\part5")
DATA = ROOT / "data"
LONG_ROOT = DATA / "long_features" / "spotting"
SHORT_ROOT = DATA / "short_features" / "classification"
LABELS = DATA / "labels"

# Part4 feature 名与维度；speed_mean(9) 本批不可用（NaN），剔除
FEATURE_NAMES = [
    "mag_mean", "mag_std", "mag_p95", "mag_max",
    "flow_x_mean", "flow_y_mean", "active_fraction",
    "frame_diff_mean", "laplacian_diff_mean", "speed_mean",
    "direction_bin_0", "direction_bin_1", "direction_bin_2", "direction_bin_3",
    "direction_bin_4", "direction_bin_5", "direction_bin_6", "direction_bin_7",
]
KEEP_COLS = [i for i in range(18) if i != 9]  # 17 列
FEAT_DIM = 4 * len(KEEP_COLS) + 4  # 68 + 4 个 valid 掩码 = 72

CLASS_BG, CLASS_MICRO, CLASS_MACRO = 0, 1, 2
CLASS_NAMES = ["background", "micro", "macro"]


@dataclass
class SequenceSample:
    """一个长序列或一个短片段。"""

    seq_id: str
    subject: str
    kind: str          # "long" | "short"
    x: np.ndarray      # [T, 72]  归一化特征 + 有效掩码
    labels: np.ndarray  # [T] 0/1/2
    total_frames: int
    micro_intervals: List[Tuple[int, int]]   # frame_idx 闭区间
    macro_intervals: List[Tuple[int, int]]
    apex_frames: List[int]
    meta: Dict


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {k: np.asarray(d[k]) for k in d.keys()}


def normalize_features(features: np.ndarray, valid_pair: np.ndarray) -> np.ndarray:
    """按序列/ROI/特征做 median-MAD 归一化，invalid 帧置 0，并拼接 valid 掩码。"""
    T = features.shape[0]
    z = np.zeros((T, 4, len(KEEP_COLS)), dtype=np.float32)
    for r in range(4):
        for j, c in enumerate(KEEP_COLS):
            x = features[:, r, c].astype(np.float64)
            mask = valid_pair[:, r].astype(bool) & np.isfinite(x)
            values = x[mask]
            if values.size < 10:
                z[:, r, j] = 0.0
                continue
            med = np.median(values)
            mad = np.median(np.abs(values - med)) * 1.4826 + 1e-9
            zr = np.clip((x - med) / mad, -6.0, 6.0)
            zr[~mask] = 0.0
            zr = np.nan_to_num(zr, nan=0.0)
            z[:, r, j] = zr
    flat = z.reshape(T, 4 * len(KEEP_COLS))
    mask = valid_pair.astype(np.float32)
    return np.concatenate([flat, mask], axis=1).astype(np.float32)


def _jpg_to_frame_map(jpg_name: np.ndarray) -> Dict[str, int]:
    return {str(n): i for i, n in enumerate(jpg_name)}


def _event_intervals(events: pd.DataFrame, jpg_map: Dict[str, int], etype: str):
    out = []
    apex = []
    for _, e in events[events.event_type == etype].iterrows():
        a = jpg_map.get(f"{int(round(float(e.onset_jpg)))}.jpg")
        b = jpg_map.get(f"{int(round(float(e.offset_jpg)))}.jpg")
        ap = jpg_map.get(f"{int(round(float(e.apex_jpg)))}.jpg")
        if a is None or b is None or b <= a:
            continue
        out.append((a, b))
        if ap is not None:
            apex.append(ap)
    return out, apex


def load_long_samples() -> List[SequenceSample]:
    events = pd.read_csv(LABELS / "long_events.csv")
    samples: List[SequenceSample] = []
    for seq_dir in sorted([p for p in LONG_ROOT.iterdir() if p.is_dir()]):
        seq_id = seq_dir.name
        d = load_npz(seq_dir / "features.npz")
        jpg_map = _jpg_to_frame_map(d["jpg_name"])
        T = d["features"].shape[0]
        x = normalize_features(d["features"], d["valid_pair"])
        labels = np.zeros(T, dtype=np.int64)
        micro_iv, micro_ap = _event_intervals(events[events.sequence_id == seq_id], jpg_map, "micro")
        macro_iv, macro_ap = _event_intervals(events[events.sequence_id == seq_id], jpg_map, "macro")
        for a, b in macro_iv:
            labels[a:b + 1] = CLASS_MACRO
        for a, b in micro_iv:  # micro 优先级高于 macro
            labels[a:b + 1] = CLASS_MICRO
        subject = seq_id.split("_")[0]  # spNO.160 / spNO.172
        samples.append(
            SequenceSample(
                seq_id=seq_id,
                subject=subject,
                kind="long",
                x=x,
                labels=labels,
                total_frames=T,
                micro_intervals=micro_iv,
                macro_intervals=macro_iv,
                apex_frames=micro_ap,
                meta={"jpg_name": d["jpg_name"]},
            )
        )
    return samples


def load_short_samples(splits: Sequence[str] = ("train", "val")) -> List[SequenceSample]:
    """短片段全部帧为 micro；用于跨被试增加正样本（不含 test 被试）。"""
    cls = pd.read_csv(LABELS / "classification.csv")
    info = {r.sample_id: r for r in cls.itertuples(index=False)}
    samples: List[SequenceSample] = []
    for split in splits:
        split_dir = SHORT_ROOT / split
        if not split_dir.is_dir():
            continue
        for label_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()]):
            for sample_dir in sorted([p for p in label_dir.iterdir() if p.is_dir()]):
                npz_path = sample_dir / "features.npz"
                if not npz_path.is_file():
                    continue
                sid = sample_dir.name
                if sid not in info:
                    continue
                d = load_npz(npz_path)
                T = d["features"].shape[0]
                x = normalize_features(d["features"], d["valid_pair"])
                labels = np.full(T, CLASS_MICRO, dtype=np.int64)
                samples.append(
                    SequenceSample(
                        seq_id=sid,
                        subject=info[sid].subject_id,
                        kind="short",
                        x=x,
                        labels=labels,
                        total_frames=T,
                        micro_intervals=[(0, T - 1)],
                        macro_intervals=[],
                        apex_frames=[],
                        meta={"split": split, "label": info[sid].label},
                    )
                )
    return samples


def make_window(x: np.ndarray, center: int, window: int) -> np.ndarray:
    """取以 center 为中心的窗口，边界用首/尾帧复制填充。"""
    T, C = x.shape
    half = window // 2
    left = center - half
    right = left + window
    idx = np.arange(left, right)
    idx = np.clip(idx, 0, T - 1)
    return x[idx].T  # [C, W]


def build_train_index(
    long_samples: Sequence[SequenceSample],
    short_samples: Sequence[SequenceSample],
    stride_bg: int = 3,
    stride_macro: int = 2,
    short_stride: int = 2,
) -> List[Tuple[SequenceSample, int]]:
    """构造训练帧索引（长序列全帧按类别降采样，短片段抽样）。"""
    index: List[Tuple[SequenceSample, int]] = []
    for s in long_samples:
        for t in range(0, s.total_frames):
            lab = int(s.labels[t])
            if lab == CLASS_BG and t % stride_bg != 0:
                continue
            if lab == CLASS_MACRO and t % stride_macro != 0:
                continue
            index.append((s, t))
    for s in short_samples:
        for t in range(0, s.total_frames, short_stride):
            index.append((s, t))
    return index


def class_counts(index: Sequence[Tuple[SequenceSample, int]]) -> Dict[int, int]:
    counts = {0: 0, 1: 0, 2: 0}
    for s, t in index:
        counts[int(s.labels[t])] += 1
    return counts


if __name__ == "__main__":
    longs = load_long_samples()
    shorts = load_short_samples()
    print("long samples:", len(longs), "frames:", sum(s.total_frames for s in longs))
    print("short samples:", len(shorts), "frames:", sum(s.total_frames for s in shorts))
    print("long subjects:", sorted({s.subject for s in longs}))
    print("long micro events:", sum(len(s.micro_intervals) for s in longs),
          "macro:", sum(len(s.macro_intervals) for s in longs))
    idx = build_train_index(longs, shorts)
    print("train index:", len(idx), "class counts:", class_counts(idx))
