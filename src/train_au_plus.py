"""AU + 外观/光流手工特征联合模型（长视频 5 折）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from postprocess import boundary_errors, event_metrics, match_intervals, probs_to_intervals, smooth_probs  # noqa: E402
from train_diffcnn import assign_folds  # noqa: E402
from train_au import build_features as au_features  # noqa: E402
from train_handcrafted import load_seq as hand_features, normalize_X  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
AU_DIR = ROOT / "data" / "au_features" / "long"
OUT = ROOT / "outputs"


def main():
    data = {}
    for p in sorted(AU_DIR.glob("*.npz")):
        sid = p.stem
        with np.load(p, allow_pickle=False) as d:
            au = np.asarray(d["au"]); y = np.asarray(d["y"])
            micro = np.asarray(d["micro_intervals"]); macro = np.asarray(d["macro_intervals"])
        h = hand_features(sid)
        n = min(len(au), h["X"].shape[0], len(y))
        X = np.concatenate([au_features(au)[:n], normalize_X(h["X"])[:n]], axis=1).astype(np.float32)
        data[sid] = {"X": X, "y": y[:n], "micro": micro, "macro": macro}
    seqs = sorted(data)
    folds = assign_folds(seqs, 5)
    print("seqs", len(seqs), "dim", data[seqs[0]]["X"].shape[1])
    all_preds = {}; results = []
    for k in range(5):
        test_ids = folds[k]
        train_ids = [s for s in seqs if s not in test_ids]
        val_ids = train_ids[::7][:3]
        fit_ids = [s for s in train_ids if s not in val_ids]
        X = np.concatenate([data[s]["X"] for s in fit_ids])
        y = np.concatenate([data[s]["y"] for s in fit_ids])
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=31, random_state=0)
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
    (OUT / "au_plus_cv.json").write_text(json.dumps({"folds": results, "overall": overall}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("overall:", {k: overall[k] for k in ("f1", "precision", "recall", "tp", "fp", "fn")})


if __name__ == "__main__":
    main()
