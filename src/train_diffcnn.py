"""Part5：基于 ROI 外观差分图 + 时空 CNN 的微表情帧级定位（5 折 CV）。"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from postprocess import boundary_errors, event_metrics, match_intervals, probs_to_intervals, smooth_probs  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
LONG_DIR = ROOT / "data" / "diff_maps" / "long"
SHORT_DIR = ROOT / "data" / "diff_maps" / "short"
OUT = ROOT / "outputs"
CKPT = OUT / "checkpoints"
CKPT.mkdir(parents=True, exist_ok=True)


class MapWindowDataset(Dataset):
    def __init__(self, index, window: int, augment: bool = False):
        self.index = list(index)  # (maps, center, label)
        self.window = window
        self.augment = augment

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        maps, center, label = self.index[i]
        T = maps.shape[0]
        half = self.window // 2
        idx = np.clip(np.arange(center - half, center - half + self.window), 0, T - 1)
        x = maps[idx]  # [W,4,32,32]
        if self.augment and random.random() < 0.5:
            x = np.clip(x.astype(np.int16) + np.random.randint(-5, 6, size=x.shape), 0, 255).astype(np.uint8)
        return torch.from_numpy(x).float().div_(255.0), torch.tensor(label, dtype=torch.long)


class DiffCNN(nn.Module):
    def __init__(self, in_ch=4, feat=64, num_classes=3, window=17):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, feat, 3, padding=1), nn.BatchNorm2d(feat), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(feat, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * window, 128), nn.ReLU(inplace=True),
                                  nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):  # [B,W,4,32,32]
        B, W, C, H, Wd = x.shape
        z = self.encoder(x.reshape(B * W, C, H, Wd)).reshape(B, W, -1)  # [B,W,feat]
        z = self.temporal(z.transpose(1, 2)).transpose(1, 2)  # [B,W,128]
        return self.head(z)


def load_maps(directory: Path) -> Dict[str, dict]:
    out = {}
    for p in sorted(directory.glob("*.npz")):
        with np.load(p, allow_pickle=False) as d:
            out[p.stem] = {k: np.asarray(d[k]) for k in d.keys()}
    return out


def build_index(longs: Dict[str, dict], shorts: Dict[str, dict], train_ids: Sequence[str],
                stride_bg=3, stride_macro=2, short_stride=3):
    index = []
    for sid in train_ids:
        d = longs[sid]; maps = d["maps"]; y = d["y"]
        for t in range(len(y)):
            c = int(y[t])
            if c == 0 and t % stride_bg:
                continue
            if c == 2 and t % stride_macro:
                continue
            index.append((maps, t, c))
    for sid, d in shorts.items():
        maps = d["maps"]
        for t in range(0, len(maps), short_stride):
            index.append((maps, t, 1))
    return index


def infer_probs(model, maps: np.ndarray, window: int, device) -> np.ndarray:
    model.eval()
    T = maps.shape[0]
    half = window // 2
    out = []
    with torch.no_grad():
        for start in range(0, T, 512):
            idxs = []
            for t in range(start, min(T, start + 512)):
                idxs.append(np.clip(np.arange(t - half, t - half + window), 0, T - 1))
            x = torch.from_numpy(maps[np.stack(idxs)]).float().div_(255.0).to(device)
            out.append(torch.softmax(model(x), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def assign_folds(ids: List[str], n_folds=5) -> Dict[int, List[str]]:
    folds = {i: [] for i in range(n_folds)}
    for subj in ["spNO.160", "spNO.172"]:
        sub = sorted([s for s in ids if s.startswith(subj)])
        for i, s in enumerate(sub):
            folds[i % n_folds].append(s)
    return folds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window", type=int, default=17)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    longs = load_maps(LONG_DIR)
    shorts = load_maps(SHORT_DIR)
    print("long maps:", len(longs), "short maps:", len(shorts))
    seq_ids = sorted(longs.keys())
    folds = assign_folds(seq_ids, args.folds)

    all_preds = {}
    fold_results = []
    for k in range(args.folds):
        test_ids = folds[k]
        train_ids = [s for s in seq_ids if s not in test_ids]
        val_ids = train_ids[::7][:3]
        fit_ids = [s for s in train_ids if s not in val_ids]
        index = build_index(longs, shorts, fit_ids)
        counts = {c: sum(1 for _, _, y in index if y == c) for c in (0, 1, 2)}
        print(f"fold {k}: windows={len(index)} counts={counts}, test={test_ids}")
        ds = MapWindowDataset(index, args.window, augment=True)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        model = DiffCNN(window=args.window).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        total = sum(counts.values())
        weight = torch.tensor([total / (3 * max(counts[c], 1)) for c in (0, 1, 2)], dtype=torch.float32, device=device)
        best = (-1, 0.5, None)
        for epoch in range(1, args.epochs + 1):
            model.train()
            for xb, yb in dl:
                xb = xb.to(device); yb = yb.to(device)
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, weight=weight, label_smoothing=0.05)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
            if epoch % 2 == 0 or epoch == args.epochs:
                val_probs = {sid: infer_probs(model, longs[sid]["maps"], args.window, device) for sid in val_ids}
                val_gts = {sid: [tuple(x) for x in longs[sid]["micro_intervals"].tolist()] for sid in val_ids}
                best_ep = (-1, 0.5)
                for thr in np.arange(0.15, 0.9, 0.05):
                    preds = {sid: probs_to_intervals(smooth_probs(val_probs[sid], 2.0), thr=float(thr),
                                                     low_thr=max(0.05, thr - 0.2)) for sid in val_ids}
                    m = event_metrics(preds, val_gts, val_ids)
                    if m["f1"] > best_ep[0]:
                        best_ep = (m["f1"], float(thr))
                print(f"  epoch {epoch}: valF1={best_ep[0]:.3f} thr={best_ep[1]:.2f}")
                if best_ep[0] > best[0]:
                    best = (best_ep[0], best_ep[1], {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()})
        model.load_state_dict(best[2])
        test_probs = {sid: infer_probs(model, longs[sid]["maps"], args.window, device) for sid in test_ids}
        preds = {sid: probs_to_intervals(smooth_probs(test_probs[sid], 2.0), thr=best[1],
                                         low_thr=max(0.05, best[1] - 0.2)) for sid in test_ids}
        gts = {sid: [tuple(x) for x in longs[sid]["micro_intervals"].tolist()] for sid in test_ids}
        m = event_metrics(preds, gts, test_ids)
        matches = []
        for sid in test_ids:
            _, _, _, mm = match_intervals(preds[sid], gts[sid]); matches += mm
        m["boundary"] = boundary_errors(matches)
        all_preds.update(preds)
        fold_results.append({"fold": k, "val_f1": best[0], "thr": best[1], "test": m})
        torch.save({"state_dict": best[2], "window": args.window, "thr": best[1]}, CKPT / f"diffcnn_fold{k}.pt")
        print(f"fold {k}: valF1={best[0]:.3f} testF1={m['f1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} tp={m['tp']} fp={m['fp']} fn={m['fn']}")

    gts = {sid: [tuple(x) for x in longs[sid]["micro_intervals"].tolist()] for sid in seq_ids}
    overall = event_metrics(all_preds, gts, seq_ids)
    summary = {"folds": fold_results, "overall": overall}
    (OUT / "diffcnn_cv.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("overall:", json.dumps({k: overall[k] for k in ("f1", "precision", "recall", "tp", "fp", "fn")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
