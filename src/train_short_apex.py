"""Part5 第一层：697 个短片段（88 名被试）上的 apex 时间定位。

输入：Part4 固定 ROI 光流特征 [T,4,17]（用 data.normalize_features 归一化）
输出：每帧 apex 分数（argmax = 预测顶点帧）
评估：官方 train/val/test 被试划分；绝对/相对 apex 误差，±1/±2 帧命中率
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import normalize_features  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
SHORT_FEAT = ROOT / "data" / "short_features" / "classification"
LABELS = ROOT / "data" / "labels"
OUT = ROOT / "outputs"
CKPT = OUT / "checkpoints"
CKPT.mkdir(parents=True, exist_ok=True)


class ApexDataset(Dataset):
    def __init__(self, records: Sequence[dict]):
        self.records = list(records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        return torch.from_numpy(r["x"]), int(r["apex"]), int(r["T"]), r["sample_id"]


def collate(batch):
    xs, apexs, Ts, ids = zip(*batch)
    maxT = max(x.shape[0] for x in xs)
    B = len(xs)
    C = xs[0].shape[1]
    xpad = torch.zeros(B, maxT, C)
    mask = torch.zeros(B, maxT, dtype=torch.bool)
    for i, x in enumerate(xs):
        T = x.shape[0]
        xpad[i, :T] = x
        mask[i, :T] = True
    return xpad, torch.tensor(apexs), torch.tensor(Ts), list(ids), mask


class ApexNet(nn.Module):
    def __init__(self, in_ch=72, channels=128, num_layers=6, dropout=0.2):
        super().__init__()
        self.input = nn.Conv1d(in_ch, channels, 1)
        layers = []
        for i in range(num_layers):
            d = 2 ** i
            layers.append(nn.Conv1d(channels, channels, 3, padding=d, dilation=d))
            layers.append(nn.BatchNorm1d(channels))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Conv1d(channels, 1, 1)

    def forward(self, x):  # [B,T,C] -> [B,T]
        z = x.transpose(1, 2)  # [B,C,T]
        z = self.input(z)
        z = self.trunk(z)
        return self.head(z).squeeze(1)  # [B,T]


def load_records() -> List[dict]:
    cls = pd.read_csv(LABELS / "classification.csv")
    info = {r.sample_id: r for r in cls.itertuples(index=False)}
    records = []
    for split in ("train", "val", "test"):
        split_dir = SHORT_FEAT / split
        if not split_dir.is_dir():
            continue
        for label_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()]):
            for sample_dir in sorted([p for p in label_dir.iterdir() if p.is_dir()]):
                sid = sample_dir.name
                npz = sample_dir / "features.npz"
                if not npz.is_file() or sid not in info:
                    continue
                row = info[sid]
                with np.load(npz, allow_pickle=False) as d:
                    features = np.asarray(d["features"]); valid = np.asarray(d["valid_pair"])
                x = normalize_features(features, valid)
                apex = int(row.rgb_apex_index0)
                if not (0 <= apex < x.shape[0]):
                    continue
                records.append({"sample_id": sid, "split": split, "label": row.label,
                                "subject": row.subject_id, "x": x, "apex": apex, "T": x.shape[0]})
    return records


def evaluate(model, records, device, batch_size=32):
    model.eval()
    ds = ApexDataset(records)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    rows = []
    with torch.no_grad():
        for x, apex, Ts, ids, mask in dl:
            logits = model(x.to(device))
            for b in range(len(ids)):
                T = int(Ts[b])
                pred = int(torch.argmax(logits[b, :T]).item())
                rows.append({"sample_id": ids[b], "T": T, "apex": int(apex[b]), "pred": pred})
    df = pd.DataFrame(rows)
    df["err"] = (df.pred - df.apex).abs()
    df["rel_err"] = df.err / np.maximum(df["T"] - 1, 1)
    return {
        "n": len(df),
        "mae_frames": float(df.err.mean()),
        "median_err_frames": float(df.err.median()),
        "mean_rel_err": float(df.rel_err.mean()),
        "hit_1": float((df.err <= 1).mean()),
        "hit_2": float((df.err <= 2).mean()),
        "hit_10pct": float((df.rel_err <= 0.10).mean()),
        "details": df[["sample_id", "T", "apex", "pred", "err", "rel_err"]].to_dict("records"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    records = load_records()
    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "val"]
    test = [r for r in records if r["split"] == "test"]
    print(f"train={len(train)} val={len(val)} test={len(test)}")
    # 简单基线
    base_pred = [int(round((r["T"] - 1) * 0.3)) for r in test]
    base_err = [abs(p - r["apex"]) for p, r in zip(base_pred, test)]
    print("baseline(0.3T) MAE:", float(np.mean(base_err)))

    train_dl = DataLoader(ApexDataset(train), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(ApexDataset(val), batch_size=32, shuffle=False, collate_fn=collate)
    model = ApexNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = {"val_mae": 1e9, "state": None}
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, apex, Ts, ids, mask in train_dl:
            x = x.to(device); apex = apex.to(device)
            logits = model(x)
            # 只对有效帧做 CE
            logits = logits.masked_fill(~mask.to(device), -1e4)
            loss = F.cross_entropy(logits, apex)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.item()) * len(ids)
        sched.step()
        if epoch % 2 == 0 or epoch == 1 or epoch == args.epochs:
            vm = evaluate(model, val, device)
            print(f"epoch {epoch:02d} loss={total/len(train):.4f} val_MAE={vm['mae_frames']:.3f} hit2={vm['hit_2']:.3f}")
            if vm["mae_frames"] < best["val_mae"]:
                best = {"val_mae": vm["mae_frames"], "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    test_m = evaluate(model, test, device)
    val_m = evaluate(model, val, device)
    print("BEST val:", {k: best[k] for k in ("val_mae",)})
    print("VAL:", {k: val_m[k] for k in ("n", "mae_frames", "median_err_frames", "mean_rel_err", "hit_1", "hit_2", "hit_10pct")})
    print("TEST:", {k: test_m[k] for k in ("n", "mae_frames", "median_err_frames", "mean_rel_err", "hit_1", "hit_2", "hit_10pct")})
    torch.save({"state_dict": best["state"], "input": 72, "note": "short-clip apex heatmap model"},
               CKPT / "apex_short_clip.pt")
    result = {"train": len(train), "val": len(val), "test": len(test),
              "val": {k: val_m[k] for k in ("n", "mae_frames", "median_err_frames", "mean_rel_err", "hit_1", "hit_2", "hit_10pct")},
              "test": {k: test_m[k] for k in ("n", "mae_frames", "median_err_frames", "mean_rel_err", "hit_1", "hit_2", "hit_10pct")},
              "test_details": test_m["details"]}
    (OUT / "short_apex_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

