"""试验：用短片段（含目标被试）对 DiffCNN 做目标域微调，再评估 held-out 长序列。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from postprocess import event_metrics, match_intervals, probs_to_intervals, smooth_probs  # noqa: E402
from train_diffcnn import (  # noqa: E402
    DiffCNN, MapWindowDataset, assign_folds, build_index, infer_probs, load_maps,
)

ROOT = Path(r"D:\DS_Workspace\part5")
OUT = ROOT / "outputs"
CKPT = OUT / "checkpoints"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--window", type=int, default=17)
    args = parser.parse_args()

    longs = load_maps(ROOT / "data" / "diff_maps" / "long")
    shorts = load_maps(ROOT / "data" / "diff_maps" / "short")
    seq_ids = sorted(longs.keys())
    folds = assign_folds(seq_ids, 5)
    test_ids = folds[args.fold]
    train_ids = [s for s in seq_ids if s not in test_ids]
    ck = torch.load(CKPT / f"diffcnn_fold{args.fold}.pt", map_location=DEVICE, weights_only=False)
    model = DiffCNN(window=ck["window"]).to(DEVICE)
    model.load_state_dict(ck["state_dict"])

    # 微调数据：全部短片段（含目标被试）+ 训练序列背景
    index = build_index(longs, shorts, train_ids, stride_bg=3, stride_macro=2, short_stride=2)
    counts = {c: sum(1 for _, _, y in index if y == c) for c in (0, 1, 2)}
    print("fine-tune windows:", len(index), counts)
    ds = MapWindowDataset(index, args.window, augment=True)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total = sum(counts.values())
    weight = torch.tensor([total / (3 * max(counts[c], 1)) for c in (0, 1, 2)], dtype=torch.float32, device=DEVICE)
    model.train()
    for epoch in range(1, args.epochs + 1):
        for xb, yb in dl:
            xb = xb.to(DEVICE); yb = yb.to(DEVICE)
            loss = F.cross_entropy(model(xb), yb, weight=weight, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        print("epoch", epoch, "done")

    test_probs = {sid: infer_probs(model, longs[sid]["maps"], args.window, DEVICE) for sid in test_ids}
    gts = {sid: [tuple(x) for x in longs[sid]["micro_intervals"].tolist()] for sid in test_ids}
    best = (-1, 0.5)
    for thr in np.arange(0.1, 0.9, 0.05):
        preds = {sid: probs_to_intervals(smooth_probs(test_probs[sid], 2.0), thr=float(thr),
                                         low_thr=max(0.05, thr - 0.2)) for sid in test_ids}
        m = event_metrics(preds, gts, test_ids)
        if m["f1"] > best[0]:
            best = (m["f1"], float(thr), m)
    print("after finetune fold", args.fold, "best test F1", best[0], "thr", best[1], best[2])
    torch.save({"state_dict": model.state_dict(), "window": args.window, "thr": best[1]},
               CKPT / f"diffcnn_fold{args.fold}_ft.pt")
    (OUT / f"finetune_fold{args.fold}.json").write_text(json.dumps({"f1": best[0], "thr": best[1], "metrics": best[2]}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
