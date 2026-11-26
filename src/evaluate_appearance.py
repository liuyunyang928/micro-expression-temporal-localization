"""外观变化分数的阈值定位 + 5 折/LOSO 评估（Part5 外观基线）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_long_samples  # noqa: E402
from postprocess import boundary_errors, event_metrics, match_intervals  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
APPEAR = ROOT / "data" / "appearance"
OUT = ROOT / "outputs"


def load_all() -> Dict[str, dict]:
    data = {}
    for p in sorted(APPEAR.glob("*.npz")):
        with np.load(p, allow_pickle=False) as d:
            data[p.stem] = {k: np.asarray(d[k]) for k in d.keys()}
    return data


def score_variants(d: dict) -> Dict[str, np.ndarray]:
    mouth = d["mouth_mean"]; lb = d["left_brow_eye_mean"]; rb = d["right_brow_eye_mean"]; nose = d["nose_mean"]
    brow = np.maximum(lb, rb)
    expr = np.maximum(mouth, brow)
    p95 = np.maximum(d["mouth_p95"], np.maximum(d["left_brow_eye_p95"], d["right_brow_eye_p95"]))
    return {
        "mouth": mouth,
        "brow": brow,
        "expr": expr,
        "expr_rel": expr - nose,
        "expr_ratio": expr / (nose + 1e-3),
        "p95_expr": p95,
    }


def detect(score: np.ndarray, k_high: float, k_low: float, min_len: int, max_len: int) -> List[Tuple[int, int]]:
    s = gaussian_filter1d(score.astype(np.float64), 2.0, mode="nearest")
    med = np.median(s)
    mad = np.median(np.abs(s - med)) * 1.4826 + 1e-9
    high = med + k_high * mad
    low = med + k_low * mad
    mask = s >= high
    intervals = []
    T = len(s)
    i = 0
    while i < T:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < T and mask[j + 1]:
            j += 1
        L, R = i, j
        while L > 0 and s[L - 1] >= low and i - L < 90:
            L -= 1
        while R < T - 1 and s[R + 1] >= low and R - j < 90:
            R += 1
        intervals.append((L, R))
        i = j + 1
    merged = []
    for a, b in intervals:
        if merged and a <= merged[-1][1] + 2:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if min_len <= b - a + 1 <= max_len]


def eval_train(data, seq_ids, variant, k_high, k_low, min_len, max_len):
    preds = {}
    for sid in seq_ids:
        preds[sid] = detect(score_variants(data[sid])[variant], k_high, k_low, min_len, max_len)
    gts = {sid: [tuple(x) for x in data[sid]["micro_intervals"].tolist()] for sid in seq_ids}
    return event_metrics(preds, gts, seq_ids)


def tune_and_eval(data, train_ids, test_ids):
    best = None
    for variant in ["mouth", "brow", "expr", "expr_rel", "expr_ratio", "p95_expr"]:
        for k_high in [1.0, 1.5, 2.0, 2.5, 3.0]:
            for k_low in [0.2, 0.5, 0.8]:
                for max_len in [64, 90, 140]:
                    m = eval_train(data, train_ids, variant, k_high, k_low, 4, max_len)
                    if best is None or m["f1"] > best[0]:
                        best = (m["f1"], variant, k_high, k_low, max_len, m)
    _, variant, k_high, k_low, max_len, train_m = best
    preds = {}
    for sid in test_ids:
        preds[sid] = detect(score_variants(data[sid])[variant], k_high, k_low, 4, max_len)
    gts = {sid: [tuple(x) for x in data[sid]["micro_intervals"].tolist()] for sid in test_ids}
    test_m = event_metrics(preds, gts, test_ids)
    matches = []
    for sid in test_ids:
        _, _, _, mm = match_intervals(preds[sid], gts[sid])
        matches += mm
    test_m["boundary"] = boundary_errors(matches)
    return {"variant": variant, "k_high": k_high, "k_low": k_low, "max_len": max_len,
            "train_f1": train_m["f1"], "test": test_m}


def assign_folds(seq_ids, n_folds=5, seed=0):
    """按被试/序列轮转（与 train_cv 相同的思路）。"""
    rng = np.random.RandomState(seed)
    folds = {i: [] for i in range(n_folds)}
    for subj in ["spNO.160", "spNO.172"]:
        ids = sorted([s for s in seq_ids if s.startswith(subj)], key=lambda s: (-len(load_all()[s]["micro_intervals"]), s))
        for i, s in enumerate(ids):
            folds[i % n_folds].append(s)
    return folds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()
    data = load_all()
    seq_ids = list(data.keys())
    folds = {}
    for subj in ["spNO.160", "spNO.172"]:
        ids = sorted([s for s in seq_ids if s.startswith(subj)],
                     key=lambda s: (-len(data[s]["micro_intervals"]), s))
        for i, s in enumerate(ids):
            folds.setdefault(i % args.n_folds, []).append(s)

    results = []
    for k in range(args.n_folds):
        test_ids = folds[k]
        train_ids = [s for s in seq_ids if s not in test_ids]
        r = tune_and_eval(data, train_ids, test_ids)
        results.append({"fold": k, "test": test_ids, **r})
        print(f"fold {k}: sel={r['variant']} k_high={r['k_high']} k_low={r['k_low']} max_len={r['max_len']} "
              f"trainF1={r['train_f1']:.3f} testF1={r['test']['f1']:.3f} "
              f"P={r['test']['precision']:.3f} R={r['test']['recall']:.3f} tp={r['test']['tp']} fp={r['test']['fp']} fn={r['test']['fn']}")
    # 汇总
    tp=fp=fn=0
    for r in results:
        tp+=r["test"]["tp"]; fp+=r["test"]["fp"]; fn+=r["test"]["fn"]
    prec=tp/(tp+fp) if tp+fp else 0; rec=tp/(tp+fn) if tp+fn else 0
    f1=2*prec*rec/(prec+rec) if prec+rec else 0
    summary={"folds": results, "overall": {"tp":tp,"fp":fp,"fn":fn,"precision":prec,"recall":rec,"f1":f1}}
    (OUT / "appearance_cv.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("overall CV:", json.dumps(summary["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
