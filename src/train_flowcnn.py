"""Part5：Part4 特征重做版——ROI 外观差分图 + Farneback 光流图，联合时空 CNN。

输入通道（16）：
- 4 个 ROI 的 appearance diff map（相对中值参考脸）
- 4 个 ROI 的 flow magnitude map
- 4 个 ROI 的 flow x map
- 4 个 ROI 的 flow y map
5 折序列 CV，帧级 3 类（bg/micro/macro），事件级 F1@IoU0.5。
"""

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
from train_diffcnn import DiffCNN, assign_folds, infer_probs  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
APP_DIR = ROOT / "data" / "diff_maps"
FLOW_DIR = ROOT / "data" / "flow_maps"
OUT = ROOT / "outputs"
CKPT = OUT / "checkpoints"
CKPT.mkdir(parents=True, exist_ok=True)


class CombinedWindowDataset(Dataset):
    def __init__(self, index, window, augment=False):
        self.index = list(index); self.window = window; self.augment = augment

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        maps, center, label = self.index[i]
        T = maps.shape[0]; half = self.window // 2
        idx = np.clip(np.arange(center - half, center + half + 1), 0, T - 1)
        x = maps[idx]
        if self.augment and random.random() < 0.5:
            x = np.clip(x.astype(np.int16) + np.random.randint(-5, 6, size=x.shape), 0, 255).astype(np.uint8)
        return torch.from_numpy(x).float().div_(255.0), torch.tensor(int(label), dtype=torch.long)


def load_combined(kind: str) -> Dict[str, dict]:
    """kind = long / short；合并 diff maps 与 flow maps。"""
    out = {}
    app_dir = APP_DIR / kind
    flow_dir = FLOW_DIR / kind
    for p in sorted(app_dir.glob("*.npz")):
        sid = p.stem
        flow_p = flow_dir / f"{sid}.npz"
        if not flow_p.is_file():
            continue
        with np.load(p, allow_pickle=False) as d:
            app = np.asarray(d["maps"]); y = np.asarray(d["y"])
            micro = np.asarray(d["micro_intervals"]) if "micro_intervals" in d else None
            macro = np.asarray(d["macro_intervals"]) if "macro_intervals" in d else None
        with np.load(flow_p, allow_pickle=False) as d:
            mag = np.asarray(d["mag"]); fx = np.asarray(d["fx"]); fy = np.asarray(d["fy"])
        maps = np.concatenate([app, mag, fx, fy], axis=1)  # [T,16,32,32]
        out[sid] = {"maps": maps, "y": y}
        if micro is not None: out[sid]["micro_intervals"] = micro
        if macro is not None: out[sid]["macro_intervals"] = macro
    return out


def build_index(longs, shorts, train_ids, stride_bg=3, stride_macro=2, short_stride=3):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window", type=int, default=17)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)

    longs = load_combined("long")
    shorts = load_combined("short")
    print("long:", len(longs), "short:", len(shorts))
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
        print(f"fold {k}: windows={len(index)} counts={counts}")
        ds = CombinedWindowDataset(index, args.window, augment=True)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        model = DiffCNN(in_ch=16, window=args.window).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        total = sum(counts.values())
        weight = torch.tensor([total / (3 * max(counts[c], 1)) for c in (0, 1, 2)], dtype=torch.float32, device=device)
        best = (-1, 0.5, None)
        for epoch in range(1, args.epochs + 1):
            model.train()
            for xb, yb in dl:
                xb = xb.to(device); yb = yb.to(device)
                loss = F.cross_entropy(model(xb), yb, weight=weight, label_smoothing=0.05)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
            if epoch % 2 == 0 or epoch == args.epochs:
                val_probs = {sid: infer_probs(model, longs[sid]["maps"], args.window, device) for sid in val_ids}
                val_gts = {sid: [tuple(x) for x in longs[sid]["micro_intervals"].tolist()] for sid in val_ids}
                be = (-1, 0.5)
                for thr in np.arange(0.15, 0.9, 0.05):
                    preds = {sid: probs_to_intervals(smooth_probs(val_probs[sid], 2.0), thr=float(thr),
                                                     low_thr=max(0.05, thr - 0.2)) for sid in val_ids}
                    m = event_metrics(preds, val_gts, val_ids)
                    if m["f1"] > be[0]: be = (m["f1"], float(thr))
                print(f"  epoch {epoch}: valF1={be[0]:.3f} thr={be[1]:.2f}")
                if be[0] > best[0]:
                    best = (be[0], be[1], {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()})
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
        torch.save({"state_dict": best[2], "window": args.window, "thr": best[1]}, CKPT / f"flowcnn_fold{k}.pt")
        print(f"fold {k}: valF1={best[0]:.3f} testF1={m['f1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} tp={m['tp']} fp={m['fp']} fn={m['fn']}")

    gts = {sid: [tuple(x) for x in longs[sid]["micro_intervals"].tolist()] for sid in seq_ids}
    overall = event_metrics(all_preds, gts, seq_ids)
    (OUT / "flowcnn_cv.json").write_text(json.dumps({"folds": fold_results, "overall": overall}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("overall:", {k: overall[k] for k in ("f1", "precision", "recall", "tp", "fp", "fn")})


if __name__ == "__main__":
    main()
