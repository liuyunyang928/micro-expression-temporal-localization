"""用 Part2 的 5 点 landmark 轨迹构造运动特征，训练长视频 spotting（对照/快速验证）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from postprocess import boundary_errors, event_metrics, match_intervals, probs_to_intervals, smooth_probs  # noqa: E402
from train_diffcnn import assign_folds  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
LM_ROOT = Path(r"D:\MicroExpression\outputs\spotting")
LABELS = ROOT / "data" / "labels"
OUT = ROOT / "outputs"
COLS = ["r_eye_x", "r_eye_y", "l_eye_x", "l_eye_y", "nose_x", "nose_y",
        "r_mouth_x", "r_mouth_y", "l_mouth_x", "l_mouth_y"]


def load_seq(seq: str) -> dict:
    lm = pd.read_csv(LM_ROOT / seq / "landmarks.csv")
    ev = pd.read_csv(LABELS / "long_events.csv")
    ev = ev[ev.sequence_id == seq]
    jpg2idx = {str(j): int(i) for i, j in zip(lm.frame_idx, lm.jpg_name)}
    y = np.zeros(len(lm), dtype=np.int64)
    micro, macro = [], []
    for _, e in ev.iterrows():
        a = jpg2idx.get(f"{int(round(float(e.onset_jpg)))}.jpg")
        b = jpg2idx.get(f"{int(round(float(e.offset_jpg)))}.jpg")
        if a is None or b is None or b <= a:
            continue
        (micro if e.event_type == "micro" else macro).append((a, b))
    for a, b in macro:
        y[a:b + 1] = 2
    for a, b in micro:
        y[a:b + 1] = 1
    P = lm[COLS].to_numpy(np.float64)
    # 归一化：以两眼距离为单位，以两眼中点为原点
    re = P[:, :2]; le = P[:, 2:4]; nose = P[:, 4:6]; rm = P[:, 6:8]; lm_ = P[:, 8:10]
    eye_mid = (re + le) / 2
    eye_d = np.linalg.norm(le - re, axis=1) + 1e-6
    Q = np.stack([(re - eye_mid) / eye_d[:, None], (le - eye_mid) / eye_d[:, None],
                  (nose - eye_mid) / eye_d[:, None], (rm - eye_mid) / eye_d[:, None],
                  (lm_ - eye_mid) / eye_d[:, None]], axis=1)  # [T,5,2]
    T = len(Q)
    flat = Q.reshape(T, -1)
    vel = np.vstack([np.zeros((1, flat.shape[1])), np.diff(flat, axis=0)])
    acc = np.vstack([np.zeros((1, flat.shape[1])), np.diff(vel, axis=0)])
    # 关键几何量
    d_eye = eye_d
    d_mouth = np.linalg.norm(rm - lm_, axis=1) / d_eye
    d_nose_mouth = np.linalg.norm((rm + lm_) / 2 - nose, axis=1) / d_eye
    d_eye_mouth = np.linalg.norm((rm + lm_) / 2 - eye_mid, axis=1) / d_eye
    mouth_center = ((rm + lm_) / 2 - eye_mid) / eye_d[:, None]
    feat = [flat, vel, acc, np.stack([d_mouth, d_nose_mouth, d_eye_mouth], axis=1), mouth_center]
    for size in (5, 11, 21):
        feat.append(uniform_filter1d(np.hstack([vel, np.stack([d_mouth, d_nose_mouth, d_eye_mouth], axis=1)]), size=size, axis=0, mode="nearest"))
    X = np.concatenate(feat, axis=1).astype(np.float32)
    return {"X": X, "y": y, "micro": np.array(micro), "macro": np.array(macro), "T": T}


def normalize_X(X):
    med = np.median(X, axis=0, keepdims=True)
    mad = np.median(np.abs(X - med), axis=0, keepdims=True) * 1.4826 + 1e-6
    return np.clip((X - med) / mad, -8, 8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    seqs = sorted(p.name for p in LM_ROOT.iterdir() if p.is_dir() and (p / "landmarks.csv").is_file())
    data = {s: load_seq(s) for s in seqs}
    folds = assign_folds(seqs, args.folds)
    print("seqs", len(seqs), "dim", data[seqs[0]]["X"].shape[1])
    all_preds = {}
    results = []
    for k in range(args.folds):
        test_ids = folds[k]
        train_ids = [s for s in seqs if s not in test_ids]
        val_ids = train_ids[::7][:3]
        fit_ids = [s for s in train_ids if s not in val_ids]
        X = np.concatenate([normalize_X(data[s]["X"]) for s in fit_ids])
        y = np.concatenate([data[s]["y"] for s in fit_ids])
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_leaf_nodes=31, random_state=0)
        clf.fit(X, y, sample_weight=np.where(y == 1, 3.0, np.where(y == 2, 1.5, 1.0)))

        def predict(sid):
            p = clf.predict_proba(normalize_X(data[sid]["X"]))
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
    (OUT / "landmark_cv.json").write_text(json.dumps({"folds": results, "overall": overall}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("overall:", {k: overall[k] for k in ("f1", "precision", "recall", "tp", "fp", "fn")})


if __name__ == "__main__":
    main()
