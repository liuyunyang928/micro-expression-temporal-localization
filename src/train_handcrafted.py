"""选手工特征：外观差分 + Farneback 光流统计 + 时序上下文，HistGradientBoosting 5 折。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from postprocess import boundary_errors, event_metrics, match_intervals, probs_to_intervals, smooth_probs  # noqa: E402
from train_diffcnn import assign_folds  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
OUT = ROOT / "outputs"
APP = ROOT / "data" / "diff_maps" / "long"
FLOW = ROOT / "data" / "flow_maps" / "long"


def load_seq(sid: str) -> dict:
    with np.load(APP / f"{sid}.npz", allow_pickle=False) as d:
        app = np.asarray(d["maps"]).astype(np.float32)  # [T,4,32,32]
        y = np.asarray(d["y"]); micro = np.asarray(d["micro_intervals"]); macro = np.asarray(d["macro_intervals"])
    with np.load(FLOW / f"{sid}.npz", allow_pickle=False) as d:
        mag = np.asarray(d["mag"]).astype(np.float32) / 255.0 * 8.0
        fx = np.asarray(d["fx"]).astype(np.float32) / 255.0 * 8.0 - 4.0
        fy = np.asarray(d["fy"]).astype(np.float32) / 255.0 * 8.0 - 4.0
    T = app.shape[0]
    feats = []
    # 每 ROI 的基础统计
    app_mean = app.mean(axis=(2, 3)); app_p95 = np.percentile(app, 95, axis=(2, 3))
    mag_mean = mag.mean(axis=(2, 3)); mag_p95 = np.percentile(mag, 95, axis=(2, 3)); mag_max = mag.max(axis=(2, 3))
    fx_mean = fx.mean(axis=(2, 3)); fy_mean = fy.mean(axis=(2, 3))
    motion_area = (mag > 0.5).mean(axis=(2, 3))
    # 方向熵（按幅值加权）
    angle = np.arctan2(fy, fx)
    hist = np.zeros((T, 4, 8), dtype=np.float32)
    for b in range(8):
        lo = -np.pi + b * np.pi / 4
        hist[:, :, b] = ((angle >= lo) & (angle < lo + np.pi / 4)).astype(np.float32).mean(axis=(2, 3))
    ent = -(hist * np.log(hist + 1e-6)).sum(axis=2) / np.log(8)
    base = np.concatenate([app_mean, app_p95, mag_mean, mag_p95, mag_max, fx_mean, fy_mean, motion_area, ent], axis=1)  # [T,4*9]
    feats.append(base)
    # 跨 ROI 组合
    expr = np.maximum(app_mean[:, [0, 1]], app_mean[:, [3, 3]])  # 左眉/右眉/嘴
    comb = np.stack([app_mean.max(1), app_p95.max(1), mag_mean.max(1), mag_p95.max(1), mag_max.max(1),
                     app_mean.max(1) - app_mean[:, 2], mag_mean.max(1) - mag_mean[:, 2]], axis=1)
    feats.append(comb)
    # 时序上下文（关键通道）
    keys = np.stack([app_mean.max(1), app_p95.max(1), mag_mean.max(1), mag_p95.max(1)], axis=1)  # [T,4]
    for size in (5, 11, 21):
        feats.append(uniform_filter1d(keys, size=size, axis=0, mode="nearest"))
    feats.append(np.vstack([np.zeros((1, keys.shape[1])), np.diff(keys, axis=0)]))
    X = np.concatenate(feats, axis=1).astype(np.float32)
    return {"X": X, "y": y, "micro": micro, "macro": macro, "T": T}


def normalize_X(X):
    med = np.median(X, axis=0, keepdims=True)
    mad = np.median(np.abs(X - med), axis=0, keepdims=True) * 1.4826 + 1e-6
    return np.clip((X - med) / mad, -8, 8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    seq_ids = sorted(p.stem for p in APP.glob("*.npz"))
    data = {sid: load_seq(sid) for sid in seq_ids}
    folds = assign_folds(seq_ids, args.folds)
    print("seqs", len(seq_ids), "feat dim", data[seq_ids[0]]["X"].shape[1])

    all_preds = {}
    fold_results = []
    for k in range(args.folds):
        test_ids = folds[k]
        train_ids = [s for s in seq_ids if s not in test_ids]
        val_ids = train_ids[::7][:3]
        fit_ids = [s for s in train_ids if s not in val_ids]
        X = np.concatenate([normalize_X(data[s]["X"]) for s in fit_ids])
        y = np.concatenate([data[s]["y"] for s in fit_ids])
        cnt = {c: int((y == c).sum()) for c in (0, 1, 2)}
        sw = np.where(y == 1, 3.0, np.where(y == 2, 1.5, 1.0))
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_leaf_nodes=31, random_state=0)
        clf.fit(X, y, sample_weight=sw)
        print(f"fold {k}: counts={cnt}")

        def predict(sid):
            p = clf.predict_proba(normalize_X(data[sid]["X"]))
            mi = list(clf.classes_).index(1) if 1 in clf.classes_ else 0
            return p[:, mi]

        val_probs = {sid: predict(sid) for sid in val_ids}
        val_gts = {sid: [tuple(a) for a in data[sid]["micro"].tolist()] for sid in val_ids}
        best = (-1, 0.5)
        for thr in np.arange(0.1, 0.9, 0.05):
            preds = {sid: probs_to_intervals(smooth_probs(val_probs[sid], 2.0), thr=float(thr),
                                             low_thr=max(0.05, thr - 0.2)) for sid in val_ids}
            m = event_metrics(preds, val_gts, val_ids)
            if m["f1"] > best[0]: best = (m["f1"], float(thr))
        test_probs = {sid: predict(sid) for sid in test_ids}
        preds = {sid: probs_to_intervals(smooth_probs(test_probs[sid], 2.0), thr=best[1],
                                         low_thr=max(0.05, best[1] - 0.2)) for sid in test_ids}
        gts = {sid: [tuple(a) for a in data[sid]["micro"].tolist()] for sid in test_ids}
        m = event_metrics(preds, gts, test_ids)
        matches = []
        for sid in test_ids:
            _, _, _, mm = match_intervals(preds[sid], gts[sid]); matches += mm
        m["boundary"] = boundary_errors(matches)
        all_preds.update(preds)
        fold_results.append({"fold": k, "val_f1": best[0], "thr": best[1], "test": m})
        print(f"fold {k}: valF1={best[0]:.3f} testF1={m['f1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} tp={m['tp']} fp={m['fp']} fn={m['fn']}")
    gts = {sid: [tuple(a) for a in data[sid]["micro"].tolist()] for sid in seq_ids}
    overall = event_metrics(all_preds, gts, seq_ids)
    (OUT / "handcrafted_cv.json").write_text(json.dumps({"folds": fold_results, "overall": overall}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("overall:", {k: overall[k] for k in ("f1", "precision", "recall", "tp", "fp", "fn")})


if __name__ == "__main__":
    main()
