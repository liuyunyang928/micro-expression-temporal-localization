"""基于 ROI 外观变化分数的帧级模型（HistGradientBoosting + 5 折 CV）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_long_samples  # noqa: E402
from postprocess import boundary_errors, event_metrics, match_intervals, probs_to_intervals  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
APPEAR = ROOT / "data" / "appearance"
APPEAR_SHORT = ROOT / "data" / "appearance_short"
OUT = ROOT / "outputs"

SCORE_KEYS = ["mouth_mean", "left_brow_eye_mean", "right_brow_eye_mean", "nose_mean",
              "mouth_p95", "left_brow_eye_p95", "right_brow_eye_p95"]


def load_long() -> Dict[str, dict]:
    data = {}
    for p in sorted(APPEAR.glob("*.npz")):
        with np.load(p, allow_pickle=False) as d:
            data[p.stem] = {k: np.asarray(d[k]) for k in d.keys()}
    return data


def load_short() -> List[dict]:
    out = []
    for p in sorted(APPEAR_SHORT.glob("*.npz")):
        with np.load(p, allow_pickle=False) as d:
            out.append({k: np.asarray(d[k]) for k in d.keys()})
    return out


def score_matrix(d: dict) -> np.ndarray:
    """[T, 7] 原始外观分数。"""
    return np.stack([d[k] for k in SCORE_KEYS], axis=1).astype(np.float64)


def robust_norm(x: np.ndarray) -> np.ndarray:
    med = np.median(x, axis=0, keepdims=True)
    mad = np.median(np.abs(x - med), axis=0, keepdims=True) * 1.4826 + 1e-9
    return np.clip((x - med) / mad, -6, 6)


def build_features(d: dict) -> np.ndarray:
    x = robust_norm(score_matrix(d))  # [T,7]
    feats = [x]
    for size in (5, 11, 21):
        feats.append(uniform_filter1d(x, size=size, axis=0, mode="nearest"))
        feats.append(uniform_filter1d(x ** 2, size=size, axis=0, mode="nearest") ** 0.5)
    feats.append(np.vstack([np.zeros((1, x.shape[1])), np.diff(x, axis=0)]))
    # 组合特征：brow/expr 相对 nose
    lb, rb, mouth, nose = x[:, 1], x[:, 2], x[:, 0], x[:, 3]
    brow = np.maximum(lb, rb); expr = np.maximum(mouth, brow)
    comb = np.stack([expr, brow, expr - nose, mouth - nose, brow - nose], axis=1)
    feats.append(comb)
    return np.concatenate(feats, axis=1).astype(np.float32)


def assign_folds(ids: List[str], n_folds=5) -> Dict[int, List[str]]:
    folds = {i: [] for i in range(n_folds)}
    for subj in ["spNO.160", "spNO.172"]:
        sub = sorted([s for s in ids if s.startswith(subj)])
        for i, s in enumerate(sub):
            folds[i % n_folds].append(s)
    return folds


def predict_sequence(clf, feat: np.ndarray) -> np.ndarray:
    proba = clf.predict_proba(feat)
    mi = list(clf.classes_).index(1) if 1 in clf.classes_ else 0
    return proba[:, mi]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    data = load_long()
    shorts = load_short()
    print("long:", len(data), "short:", len(shorts))
    seq_ids = sorted(data.keys())
    folds = assign_folds(seq_ids, args.folds)

    all_preds = {}
    fold_results = []
    for k in range(args.folds):
        test_ids = folds[k]
        train_ids = [s for s in seq_ids if s not in test_ids]
        val_ids = train_ids[::7][:3] if len(train_ids) > 3 else train_ids[:3]
        train_ids = [s for s in train_ids if s not in val_ids]
        X, y = [], []
        for sid in train_ids:
            d = data[sid]
            X.append(build_features(d))
            y.append(d["y"].astype(int))
        for d in shorts:
            feat = build_features(d)
            # 短片段抽样，避免过多
            idx = np.arange(0, len(feat), 3)
            X.append(feat[idx]); y.append(np.ones(len(idx), dtype=int))
        X = np.concatenate(X); y = np.concatenate(y)
        # 降采样背景
        cnt = {c: int((y == c).sum()) for c in (0, 1, 2)}
        print(f"fold {k}: train counts={cnt}")
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=31, random_state=0)
        sw = np.where(y == 1, 3.0, np.where(y == 2, 1.5, 1.0))
        clf.fit(X, y, sample_weight=sw)
        # 验证集选阈值
        val_gts = {sid: [tuple(x) for x in data[sid]["micro_intervals"].tolist()] for sid in val_ids}
        best = (-1, 0.5)
        val_probs = {sid: predict_sequence(clf, build_features(data[sid])) for sid in val_ids}
        for thr in np.arange(0.1, 0.9, 0.05):
            preds = {sid: probs_to_intervals(gaussian_filter1d(val_probs[sid], 2.0, mode="nearest"),
                                             thr=float(thr), low_thr=max(0.05, thr - 0.2))
                     for sid in val_ids}
            m = event_metrics(preds, val_gts, val_ids)
            if m["f1"] > best[0]:
                best = (m["f1"], float(thr))
        thr = best[1]
        test_probs = {sid: predict_sequence(clf, build_features(data[sid])) for sid in test_ids}
        preds = {sid: probs_to_intervals(gaussian_filter1d(test_probs[sid], 2.0, mode="nearest"),
                                         thr=thr, low_thr=max(0.05, thr - 0.2)) for sid in test_ids}
        gts = {sid: [tuple(x) for x in data[sid]["micro_intervals"].tolist()] for sid in test_ids}
        m = event_metrics(preds, gts, test_ids)
        matches = []
        for sid in test_ids:
            _, _, _, mm = match_intervals(preds[sid], gts[sid]); matches += mm
        m["boundary"] = boundary_errors(matches)
        all_preds.update(preds)
        fold_results.append({"fold": k, "val_f1": best[0], "thr": thr, "test": m})
        print(f"fold {k}: valF1={best[0]:.3f} thr={thr:.2f} testF1={m['f1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} tp={m['tp']} fp={m['fp']} fn={m['fn']}")

    gts = {sid: [tuple(x) for x in data[sid]["micro_intervals"].tolist()] for sid in seq_ids}
    overall = event_metrics(all_preds, gts, seq_ids)
    (OUT / "appearance_model_cv.json").write_text(json.dumps({"folds": fold_results, "overall": overall}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("overall:", json.dumps({k: overall[k] for k in ("f1", "precision", "recall", "tp", "fp", "fn")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
