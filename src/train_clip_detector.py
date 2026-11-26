"""Part5：用 697 个短片段（88 被试）训练"窗口是否微表情"检测器，再滑窗定位长视频。

训练正样本：train/val 的短片段（每个 clip 重采样到 L 帧）
训练负样本：训练用长序列中的背景/宏表情窗口
测试：长视频滑窗打分 + 阈值/合并成区间，按 5 折序列 CV 评估 micro F1@IoU0.5
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import normalize_features  # noqa: E402
from postprocess import boundary_errors, event_metrics, match_intervals, probs_to_intervals, smooth_probs  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
LONG_FEAT = ROOT / "data" / "long_features" / "spotting"
SHORT_FEAT = ROOT / "data" / "short_features" / "classification"
LABELS = ROOT / "data" / "labels"
OUT = ROOT / "outputs"
CKPT = OUT / "checkpoints"
CKPT.mkdir(parents=True, exist_ok=True)
L = 32  # 统一窗口长度（重采样）


def resample_features(x: np.ndarray, L: int) -> np.ndarray:
    T, C = x.shape
    if T == L:
        return x.astype(np.float32)
    src = np.linspace(0, T - 1, num=T)
    dst = np.linspace(0, T - 1, num=L)
    out = np.stack([np.interp(dst, src, x[:, c]) for c in range(C)], axis=1)
    return out.astype(np.float32)


def load_short_positive() -> List[np.ndarray]:
    cls = pd.read_csv(LABELS / "classification.csv")
    info = {r.sample_id: r for r in cls.itertuples(index=False)}
    out = []
    for split in ("train", "val"):
        split_dir = SHORT_FEAT / split
        if not split_dir.is_dir():
            continue
        for label_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()]):
            for sample_dir in sorted([p for p in label_dir.iterdir() if p.is_dir()]):
                sid = sample_dir.name
                if sid not in info:
                    continue
                with np.load(sample_dir / "features.npz", allow_pickle=False) as d:
                    x = normalize_features(np.asarray(d["features"]), np.asarray(d["valid_pair"]))
                out.append(resample_features(x, L))
    return out


def load_long() -> Dict[str, dict]:
    out = {}
    for seq_dir in sorted([p for p in LONG_FEAT.iterdir() if p.is_dir()]):
        with np.load(seq_dir / "features.npz", allow_pickle=False) as d:
            x = normalize_features(np.asarray(d["features"]), np.asarray(d["valid_pair"]))
        out[seq_dir.name] = {"x": x}
    return out


def assign_folds(ids: List[str], n_folds=5) -> Dict[int, List[str]]:
    folds = {i: [] for i in range(n_folds)}
    for subj in ("spNO.160", "spNO.172"):
        sub = sorted([s for s in ids if s.startswith(subj)])
        for i, s in enumerate(sub):
            folds[i % n_folds].append(s)
    return folds


class ClipCNN(nn.Module):
    def __init__(self, in_ch=72, L=32, channels=128):
        super().__init__()
        layers = [nn.Conv1d(in_ch, channels, 3, padding=1), nn.BatchNorm1d(channels), nn.ReLU(inplace=True)]
        for _ in range(3):
            layers += [nn.Conv1d(channels, channels, 3, padding=1, dilation=2), nn.BatchNorm1d(channels),
                       nn.ReLU(inplace=True), nn.MaxPool1d(2)]
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(channels, 64),
                                  nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x):  # [B,L,C]
        return self.head(self.trunk(x.transpose(1, 2))).squeeze(1)


def windows_from_sequence(x, y, length, stride, want_label=None):
    T = len(x)
    for st in range(0, T - length + 1, stride):
        lab = y[st:st + length]
        if want_label is not None:
            if want_label == 0 and lab.sum() > 0:
                continue
            if want_label == 2 and not (lab == 2).any():
                continue
        yield st, x[st:st + length]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)

    positives = load_short_positive()
    longs = load_long()
    # 标签从 appearance 的 npz 拿（含 y）
    labels = {}
    for p in (ROOT / "data" / "appearance").glob("*.npz"):
        with np.load(p, allow_pickle=False) as d:
            labels[p.stem] = {k: np.asarray(d[k]) for k in d.keys()}
    seq_ids = sorted(longs.keys())
    folds = assign_folds(seq_ids, args.folds)

    all_preds = {}
    fold_results = []
    for k in range(args.folds):
        test_ids = folds[k]
        train_ids = [s for s in seq_ids if s not in test_ids]
        val_ids = train_ids[::7][:3]
        fit_ids = [s for s in train_ids if s not in val_ids]
        negs = []
        for sid in fit_ids:
            x = longs[sid]["x"]; y = labels[sid]["y"]
            for st, w in windows_from_sequence(x, y, L, stride=4, want_label=0):
                if random.random() < 0.35:
                    negs.append(resample_features(w, L))
            for st, w in windows_from_sequence(x, y, L, stride=6, want_label=2):
                if random.random() < 0.5:
                    negs.append(resample_features(w, L))
        X = np.stack(positives + negs)
        ylab = np.array([1] * len(positives) + [0] * len(negs), dtype=np.float32)
        order = np.random.permutation(len(X)); X = X[order]; ylab = ylab[order]
        print(f"fold {k}: positives={len(positives)} negatives={len(negs)}")
        ds = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(ylab))
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
        model = ClipCNN().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        w_pos = len(negs) / max(len(positives), 1)
        weight = torch.tensor(w_pos, dtype=torch.float32, device=device)
        best = (-1, 0.5, None)
        for epoch in range(1, args.epochs + 1):
            model.train()
            for xb, yb in dl:
                xb = xb.to(device); yb = yb.to(device)
                loss = F.binary_cross_entropy_with_logits(model(xb), yb, pos_weight=weight)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            if epoch % 2 == 0 or epoch == args.epochs:
                # val：滑窗打分
                val_scores, val_gts = {}, {}
                for sid in val_ids:
                    val_scores[sid] = slide_scores(model, longs[sid]["x"], device)
                    val_gts[sid] = [tuple(a) for a in labels[sid]["micro_intervals"].tolist()]
                for thr in np.arange(0.2, 0.9, 0.05):
                    preds = {sid: probs_to_intervals(smooth_probs(val_scores[sid], 1.5), thr=float(thr),
                                                     low_thr=max(0.05, thr - 0.2), min_len=L, max_len=L * 2)
                             for sid in val_ids}
                    m = event_metrics(preds, val_gts, val_ids)
                    if m["f1"] > best[0]:
                        best = (m["f1"], float(thr), {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()})
                print(f"  epoch {epoch}: valF1={best[0]:.3f} thr={best[1]:.2f}")
        model.load_state_dict(best[2])
        torch.save({"state_dict": best[2], "L": L, "thr": best[1]}, CKPT / f"clipdet_fold{k}.pt")
        test_scores = {sid: slide_scores(model, longs[sid]["x"], device) for sid in test_ids}
        preds = {sid: probs_to_intervals(smooth_probs(test_scores[sid], 1.5), thr=best[1],
                                         low_thr=max(0.05, best[1] - 0.2), min_len=L, max_len=L * 2) for sid in test_ids}
        gts = {sid: [tuple(a) for a in labels[sid]["micro_intervals"].tolist()] for sid in test_ids}
        m = event_metrics(preds, gts, test_ids)
        matches = []
        for sid in test_ids:
            _, _, _, mm = match_intervals(preds[sid], gts[sid]); matches += mm
        m["boundary"] = boundary_errors(matches)
        all_preds.update(preds)
        fold_results.append({"fold": k, "val_f1": best[0], "thr": best[1], "test": m})
        print(f"fold {k}: valF1={best[0]:.3f} testF1={m['f1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} tp={m['tp']} fp={m['fp']} fn={m['fn']}")

    gts = {sid: [tuple(a) for a in labels[sid]["micro_intervals"].tolist()] for sid in seq_ids}
    overall = event_metrics(all_preds, gts, seq_ids)
    (OUT / "clipdet_cv.json").write_text(json.dumps({"folds": fold_results, "overall": overall}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("overall:", {k: overall[k] for k in ("f1", "precision", "recall", "tp", "fp", "fn")})


@torch.no_grad()
def slide_scores(model, x, device, stride=2):
    model.eval()
    T = len(x)
    windows = []
    starts = list(range(0, max(1, T - L + 1), stride))
    if starts[-1] + L < T:
        starts.append(T - L)
    for st in starts:
        windows.append(resample_features(x[st:st + L], L))
    X = torch.from_numpy(np.stack(windows)).to(device)
    logits = torch.cat([model(X[i:i + 256]) for i in range(0, len(X), 256)])
    scores = torch.sigmoid(logits).cpu().numpy()
    # 映射回帧级分数（窗口中心）
    out = np.zeros(T, dtype=np.float32)
    for st, sc in zip(starts, scores):
        out[max(0, st):min(T, st + L)] = np.maximum(out[max(0, st):min(T, st + L)], sc)
    return out


if __name__ == "__main__":
    main()

