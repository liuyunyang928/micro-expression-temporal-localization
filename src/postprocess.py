"""Part 5 后处理与评估：概率序列 → 区间 → 事件级指标。"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d


def smooth_probs(prob: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    if sigma <= 0:
        return prob
    return gaussian_filter1d(prob.astype(np.float64), sigma=sigma, mode="nearest")


def probs_to_intervals(
    prob_micro: np.ndarray,
    thr: float = 0.5,
    low_thr: float = 0.3,
    min_len: int = 4,
    max_len: int = 140,
    merge_gap: int = 2,
) -> List[Tuple[int, int]]:
    """对微表情概率序列做阈值 + 区域生长 + 合并，输出帧区间（闭区间）。"""
    T = len(prob_micro)
    mask = prob_micro >= thr
    intervals: List[Tuple[int, int]] = []
    i = 0
    while i < T:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < T and mask[j + 1]:
            j += 1
        # 用低阈值向两侧扩展
        left = i
        right = j
        while left > 0 and prob_micro[left - 1] >= low_thr and i - left < 80:
            left -= 1
        while right < T - 1 and prob_micro[right + 1] >= low_thr and right - j < 80:
            right += 1
        intervals.append((left, right))
        i = j + 1
    # 合并近邻
    merged: List[Tuple[int, int]] = []
    for a, b in intervals:
        if merged and a <= merged[-1][1] + merge_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    # 过滤时长
    out = [(a, b) for a, b in merged if min_len <= b - a + 1 <= max_len]
    return out


def iou(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / union if union > 0 else 0.0


def match_intervals(pred: Sequence[Tuple[int, int]], gt: Sequence[Tuple[int, int]], iou_thr: float = 0.5):
    """按 IoU 贪心一对一匹配，返回 (tp, fp, fn, matches)。"""
    used = set()
    matches = []
    for p in pred:
        best_iou = 0.0
        best_j = None
        for j, g in enumerate(gt):
            if j in used:
                continue
            v = iou(p, g)
            if v > best_iou:
                best_iou = v
                best_j = j
        if best_j is not None and best_iou >= iou_thr:
            used.add(best_j)
            matches.append((p, gt[best_j], best_iou))
    tp = len(matches)
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn, matches


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def event_metrics(
    preds: Dict[str, List[Tuple[int, int]]],
    gts: Dict[str, List[Tuple[int, int]]],
    seq_ids: Sequence[str],
    iou_thr: float = 0.5,
) -> Dict:
    tp = fp = fn = 0
    per_seq = {}
    for seq in seq_ids:
        a, b, c, matches = match_intervals(preds.get(seq, []), gts.get(seq, []), iou_thr)
        tp += a
        fp += b
        fn += c
        per_seq[seq] = prf(a, b, c)
    overall = prf(tp, fp, fn)
    overall["per_sequence"] = per_seq
    return overall


def boundary_errors(matches: Sequence[Tuple[Tuple[int, int], Tuple[int, int], float]]) -> Dict[str, float]:
    """匹配事件上的 onset/offset/中心误差（帧）。"""
    if not matches:
        return {"onset_mae": None, "offset_mae": None, "center_mae": None, "n": 0}
    onset = [abs(p[0] - g[0]) for p, g, _ in matches]
    offset = [abs(p[1] - g[1]) for p, g, _ in matches]
    center = [abs((p[0] + p[1]) / 2 - (g[0] + g[1]) / 2) for p, g, _ in matches]
    return {
        "onset_mae": float(np.mean(onset)),
        "offset_mae": float(np.mean(offset)),
        "center_mae": float(np.mean(center)),
        "n": len(matches),
    }
