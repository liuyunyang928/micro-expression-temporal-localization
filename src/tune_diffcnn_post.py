"""DiffCNN 概率后处理调优：逐序列归一化 + 峰值候选窗口，5 折评估。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parent))
from postprocess import boundary_errors, event_metrics, match_intervals, probs_to_intervals  # noqa: E402
from train_diffcnn import DiffCNN, assign_folds, infer_probs, load_maps  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
OUT = ROOT / "outputs"
CKPT = OUT / "checkpoints"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_prob(p: np.ndarray) -> np.ndarray:
    med = np.median(p); mad = np.median(np.abs(p - med)) * 1.4826 + 1e-9
    return np.clip((p - med) / mad, -6, 6)


def peak_windows(p: np.ndarray, k: int, width: int, norm: bool = True) -> list:
    s = gaussian_filter1d((normalize_prob(p) if norm else p).astype(np.float64), 2.0, mode="nearest")
    peaks, props = find_peaks(s, distance=8, prominence=0.0)
    if len(peaks) == 0:
        return []
    order = np.argsort(props["prominences"])[::-1][:k]
    out = []
    for oi in order:
        pk = int(peaks[oi]); a = max(0, pk - width // 2); b = min(len(s) - 1, pk + width // 2)
        out.append((a, b))
    return sorted(out)


def threshold_windows(p, thr, norm=True):
    s = gaussian_filter1d((normalize_prob(p) if norm else p).astype(np.float64), 2.0, mode="nearest")
    if norm:
        thr_n = thr
    else:
        thr_n = thr
    intervals = []
    mask = s >= thr_n
    i = 0
    T = len(s)
    while i < T:
        if not mask[i]:
            i += 1; continue
        j = i
        while j + 1 < T and mask[j + 1]:
            j += 1
        intervals.append((i, j)); i = j + 1
    return intervals


def main():
    longs = load_maps(ROOT / "data" / "diff_maps" / "long")
    seq_ids = sorted(longs.keys())
    folds = assign_folds(seq_ids, 5)
    results = []
    for k in range(5):
        test_ids = folds[k]
        train_ids = [s for s in seq_ids if s not in test_ids]
        val_ids = train_ids[::7][:3]
        ck = torch.load(CKPT / f"diffcnn_fold{k}.pt", map_location=DEVICE, weights_only=False)
        model = DiffCNN(window=ck["window"]).to(DEVICE)
        model.load_state_dict(ck["state_dict"])
        val_probs = {sid: infer_probs(model, longs[sid]["maps"], ck["window"], DEVICE) for sid in val_ids}
        test_probs = {sid: infer_probs(model, longs[sid]["maps"], ck["window"], DEVICE) for sid in test_ids}
        val_gts = {sid: [tuple(x) for x in longs[sid]["micro_intervals"].tolist()] for sid in val_ids}
        test_gts = {sid: [tuple(x) for x in longs[sid]["micro_intervals"].tolist()] for sid in test_ids}

        # 方案 A：逐序列归一化 + 阈值
        best_a = (-1, None)
        for thr in np.arange(1.0, 4.1, 0.25):
            preds = {sid: threshold_windows(val_probs[sid], thr, norm=True) for sid in val_ids}
            m = event_metrics(preds, val_gts, val_ids)
            if m["f1"] > best_a[0]: best_a = (m["f1"], float(thr))
        preds_a = {sid: threshold_windows(test_probs[sid], best_a[1], norm=True) for sid in test_ids}
        m_a = event_metrics(preds_a, test_gts, test_ids)

        # 方案 B：top-K 峰值窗口（宽度、K 在 val 上选）
        best_b = (-1, None, None, None)
        for kk in [1, 2, 3, 5, 8]:
            for width in [12, 16, 20, 24, 32, 40]:
                preds = {sid: peak_windows(val_probs[sid], kk, width) for sid in val_ids}
                m = event_metrics(preds, val_gts, val_ids)
                if m["f1"] > best_b[0]: best_b = (m["f1"], kk, width, float("nan"))
        preds_b = {sid: peak_windows(test_probs[sid], best_b[1], best_b[2]) for sid in test_ids}
        m_b = event_metrics(preds_b, test_gts, test_ids)

        # 方案 C：A+B 合并去重
        preds_c = {sid: preds_a[sid] + preds_b[sid] for sid in test_ids}
        m_c = event_metrics(preds_c, test_gts, test_ids)

        print(f"fold {k}: A(normThr={best_a[1]}): valSelF1={best_a[0]:.3f} testF1={m_a['f1']:.3f} | "
              f"B(K={best_b[1]},w={best_b[2]}): valSelF1={best_b[0]:.3f} testF1={m_b['f1']:.3f} | C testF1={m_c['f1']:.3f}")
        results.append({"fold": k, "A": {"thr": best_a[1], "val_f1": best_a[0], "test": m_a},
                        "B": {"k": best_b[1], "width": best_b[2], "val_f1": best_b[0], "test": m_b},
                        "C": {"test": m_c}})

    # 汇总 A/B/C
    for name in ["A", "B", "C"]:
        tp = fp = fn = 0
        for r in results:
            m = r[name]["test"]
            tp += m["tp"]; fp += m["fp"]; fn += m["fn"]
        prec = tp / (tp + fp) if tp + fp else 0; rec = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        print(f"overall {name}: F1={f1:.4f} P={prec:.4f} R={rec:.4f} tp={tp} fp={fp} fn={fn}")
    (OUT / "diffcnn_post_tuning.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

