"""Py-Feat AU 特征 → 长视频微表情 spotting（5 折）"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from postprocess import boundary_errors, event_metrics, match_intervals, probs_to_intervals, smooth_probs  # noqa: E402
from train_diffcnn import assign_folds  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
AU_DIR = ROOT / "data" / "au_features" / "long"
OUT = ROOT / "outputs"


def build_features(au: np.ndarray) -> np.ndarray:
    x = au.astype(np.float64)
    # 每序列鲁棒归一化
    med = np.median(x, axis=0, keepdims=True)
    mad = np.median(np.abs(x - med), axis=0, keepdims=True) * 1.4826 + 1e-6
    x = np.clip((x - med) / mad, -8, 8)
    vel = np.vstack([np.zeros((1, x.shape[1])), np.diff(x, axis=0)])
    acc = np.vstack([np.zeros((1, vel.shape[1])), np.diff(vel, axis=0)])
    feats = [x, vel, acc]
    for size in (5, 11, 21):
        feats.append(uniform_filter1d(x, size=size, axis=0, mode="nearest"))
        feats.append(uniform_filter1d(np.abs(vel), size=size, axis=0, mode="nearest"))
    # 组合统计
    comb = np.stack([x.max(1), x.sum(1), np.abs(vel).max(1), np.abs(vel).sum(1),
                     x[:, :6].max(1), x[:, 10:14].max(1)], axis=1)
    feats.append(comb)
    return np.concatenate(feats, axis=1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    data = {}
    for p in sorted(AU_DIR.glob("*.npz")):
        with np.load(p, allow_pickle=False) as d:
            data[p.stem] = {"X": build_features(np.asarray(d["au"])),
                            "y": np.asarray(d["y"]),
                            "micro": np.asarray(d["micro_intervals"]),
                            "macro": np.asarray(d["macro_intervals"])}
    seqs = sorted(data)
    folds = assign_folds(seqs, args.folds)
    print("seqs", len(seqs), "dim", data[seqs[0]]["X"].shape[1])
    all_preds = {}
    results = []
    for k in range(args.folds):
        test_ids = folds[k]
        train_ids = [s for s in seqs if s not in test_ids]
        val_ids = train_ids[::7][:3]
        fit_ids = [s for s in train_ids if s not in val_ids]
        X = np.concatenate([data[s]["X"] for s in fit_ids])
        y = np.concatenate([data[s]["y"] for s in fit_ids])
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_leaf_nodes=31, random_state=0)
        clf.fit(X, y, sample_weight=np.where(y == 1, 3.0, np.where(y == 2, 1.5, 1.0)))

        def predict(sid):
            p = clf.predict_proba(data[sid]["X"])
            mi = list(clf.classes_).index(1) if 1 in clf.classes_ else 0
            return p[:, mi]

        val_probs = {s: predict(s) for s in val_ids}
        val_gts = {s: [tuple(a) for a in data[s]["micro"].tolist()] for s in val_ids}
        best = (-1, 0.5)
        for thr in np.arange(0.1, 0.9, 0.05):
            preds = {s: probs_to_intervals(smooth_probs(val_probs[s], 2.0), thr=float(thr), low_thr=max(0.05, thr - 0.2)) for s in val_ids}
            m = event_metrics(preds, val_gts, val_ids)
            if m["f1"] > best[0]: best = (m["f1"], float(thr))
        test_probs = {s: predict(s) for s in test_ids}
        preds = {s: probs_to_intervals(smooth_probs(test_probs[s], 2.0), thr=best[1], low_thr=max(0.05, best[1] - 0.2)) for s in test_ids}
        gts = {s: [tuple(a) for a in data[s]["micro"].tolist()] for s in test_ids}
        m = event_metrics(preds, gts, test_ids)
        matches = []
        for s in test_ids:
            _, _, _, mm = match_intervals(preds[s], gts[s]); matches += mm
        m["boundary"] = boundary_errors(matches)
        all_preds.update(preds); results.append({"fold": k, "val_f1": best[0], "thr": best[1], "test": m})
        print(f"fold {k}: valF1={best[0]:.3f} testF1={m['f1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} tp={m['tp']} fp={m['fp']} fn={m['fn']}")
    gts = {s: [tuple(a) for a in data[s]["micro"].tolist()] for s in seqs}
    overall = event_metrics(all_preds, gts, seqs)
    (OUT / "au_cv.json").write_text(json.dumps({"folds": results, "overall": overall}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("overall:", {k: overall[k] for k in ("f1", "precision", "recall", "tp", "fp", "fn")})


if __name__ == "__main__":
    main()
