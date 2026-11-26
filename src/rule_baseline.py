"""规则基线：对 Part4 的 mag_p95 / frame_diff 特征做 robust z + 平滑 + 阈值区间。

用于和学习的模型对比，并量化"只靠规则"能到多少 F1。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import KEEP_COLS, load_long_samples, load_short_samples  # noqa: E402
from postprocess import boundary_errors, event_metrics, match_intervals, probs_to_intervals  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
OUT = ROOT / "outputs"

FEATURE_INDEX = {name: i for i, name in enumerate(
    ["mag_mean", "mag_std", "mag_p95", "mag_max", "flow_x_mean", "flow_y_mean",
     "active_fraction", "frame_diff_mean", "laplacian_diff_mean", "speed_mean",
     "direction_bin_0", "direction_bin_1", "direction_bin_2", "direction_bin_3",
     "direction_bin_4", "direction_bin_5", "direction_bin_6", "direction_bin_7"]
)}


def raw_signal(features: np.ndarray, valid_pair: np.ndarray, feature: str) -> np.ndarray:
    c = FEATURE_INDEX[feature]
    z = np.zeros((features.shape[0], 4))
    for r in range(4):
        x = features[:, r, c].astype(np.float64)
        mask = valid_pair[:, r].astype(bool) & np.isfinite(x)
        vals = x[mask]
        if vals.size < 10:
            continue
        med = np.median(vals)
        mad = np.median(np.abs(vals - med)) * 1.4826 + 1e-9
        zr = np.clip((x - med) / mad, -8, 8)
        zr[~mask] = 0.0
        z[:, r] = zr
    return np.max(z[:, [0, 1, 3]], axis=1)


def signal_for(sample, feature: str) -> np.ndarray:
    # sample.x 已经归一化过；从 72 维中取前 68 维对应原始列位置
    T = sample.total_frames
    x = sample.x[:, :68].reshape(T, 4, 17)
    j = KEEP_COLS.index(FEATURE_INDEX[feature])
    z = np.max(x[:, [0, 1, 3], j], axis=1) if False else None
    # 直接用归一化特征；取三个表情 ROI 的最大值
    return np.max(x[:, [0, 1, 3], j], axis=1)


def predict(samples, feature: str, sigma: float, thr: float) -> Dict[str, List[Tuple[int, int]]]:
    preds = {}
    for s in samples:
        score = gaussian_filter1d(signal_for(s, feature), sigma=sigma, mode="nearest")
        # 归一化到 [0,1] 便于统一阈值
        lo, hi = np.percentile(score, 5), np.percentile(score, 95)
        p = np.clip((score - lo) / (hi - lo + 1e-9), 0, 1)
        preds[s.seq_id] = probs_to_intervals(p, thr=thr, low_thr=max(0.05, thr - 0.2), min_len=4, max_len=140)
    return preds


def score_params(samples, feature, sigma, thr):
    preds = predict(samples, feature, sigma, thr)
    gts = {s.seq_id: s.micro_intervals for s in samples}
    m = event_metrics(preds, gts, [s.seq_id for s in samples])
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature", default="mag_p95")
    parser.add_argument("--out", default=str(OUT / "rule_baseline.json"))
    args = parser.parse_args()
    long_samples = load_long_samples()
    by_subject = {}
    for s in long_samples:
        by_subject.setdefault(s.subject, []).append(s)

    results = {}
    for train_subject, test_subject in [("spNO.160", "spNO.172"), ("spNO.172", "spNO.160")]:
        train = by_subject[train_subject]
        # 用训练被试的 3 段做参数选择
        val = [s for i, s in enumerate(train) if i in (1, 5, 9)]
        test = by_subject[test_subject]
        best = (-1, None)
        for feature in ["mag_p95", "mag_mean", "frame_diff_mean"]:
            for sigma in [1.0, 2.0, 3.0]:
                for thr in np.arange(0.2, 0.9, 0.05):
                    m = score_params(val, feature, sigma, float(thr))
                    if m["f1"] > best[0]:
                        best = (m["f1"], (feature, sigma, float(thr)))
        feature, sigma, thr = best[1]
        test_preds = predict(test, feature, sigma, thr)
        gts = {s.seq_id: s.micro_intervals for s in test}
        test_m = event_metrics(test_preds, gts, [s.seq_id for s in test])
        matches = []
        for s in test:
            _, _, _, mm = match_intervals(test_preds[s.seq_id], gts[s.seq_id])
            matches += mm
        test_m["boundary"] = boundary_errors(matches)
        results[f"{train_subject}->{test_subject}"] = {
            "selected": {"feature": feature, "sigma": sigma, "thr": thr},
            "val_f1": best[0], "test": test_m,
        }
        print(f"{train_subject}->{test_subject}: sel={feature},sigma={sigma},thr={thr:.2f} "
              f"valF1={best[0]:.3f} testF1={test_m['f1']:.3f} P={test_m['precision']:.3f} R={test_m['recall']:.3f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
