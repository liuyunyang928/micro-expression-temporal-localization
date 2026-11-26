"""5 折（按序列分组）交叉验证：同一批 26 段长视频内评估定位性能。

说明：CASME3 Part A 只有 spNO.160 / spNO.172 两名被测的长视频，
严格"跨被试"评估无法从 2 人得到可靠结论；本脚本采用课程项目常用的
"留出序列" 5 折评估，并在报告中同时给出跨被试 LOSO 结果作为对照。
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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import (  # noqa: E402
    CLASS_MACRO, CLASS_MICRO, SequenceSample,
    build_train_index, class_counts, load_long_samples, load_short_samples,
)
from models import WindowCNN  # noqa: E402
from postprocess import (  # noqa: E402
    boundary_errors, event_metrics, match_intervals, probs_to_intervals, smooth_probs,
)
from train_loso import WindowDataset, infer_sequence, pick_val_sequences, tune_threshold  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
OUT = ROOT / "outputs"
CKPT = OUT / "checkpoints"


def assign_folds(long_samples: Sequence[SequenceSample], n_folds: int = 5, seed: int = 0) -> Dict[int, List[SequenceSample]]:
    """按被试分别排序（微表情数降序），轮转分配，保证每折都有 micro 事件。"""
    folds: Dict[int, List[SequenceSample]] = {i: [] for i in range(n_folds)}
    for subject in sorted({s.subject for s in long_samples}):
        seqs = sorted([s for s in long_samples if s.subject == subject],
                      key=lambda s: (-len(s.micro_intervals), s.seq_id))
        for i, s in enumerate(seqs):
            folds[i % n_folds].append(s)
    return folds


def train_model(train_long, short_samples, val_long, window, device, args):
    train_fit = [s for s in train_long if s.seq_id not in {v.seq_id for v in val_long}]
    index = build_train_index(train_fit, short_samples, stride_bg=3, stride_macro=2, short_stride=2)
    counts = class_counts(index)
    ds = WindowDataset(index, window, augment=True)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    total = sum(counts.values())
    weights = {c: total / (3 * max(counts[c], 1)) for c in counts}
    w = torch.tensor([weights[0], weights[1], weights[2]], dtype=torch.float32, device=device)
    model = WindowCNN(in_channels=index[0][0].x.shape[1], num_classes=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    val_by_id = {s.seq_id: s for s in val_long}
    val_ids = [s.seq_id for s in val_long]
    best = (-1.0, 0.5, None, -1)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in dl:
            xb = xb.to(device); yb = yb.to(device)
            logits = model(xb)
            loss = nn.functional.cross_entropy(logits, yb, weight=w, label_smoothing=0.05)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_probs = {s.seq_id: infer_sequence(model, s, window, device) for s in val_long}
            thr, info = tune_threshold(val_probs, val_by_id, val_ids, args.smooth)
            if info["val_f1"] > best[0]:
                best = (info["val_f1"], thr, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch)
    model.load_state_dict(best[2])
    return model, best


def evaluate(model, samples, window, device, smooth, thr):
    probs = {s.seq_id: infer_sequence(model, s, window, device) for s in samples}
    preds = {}
    for s in samples:
        preds[s.seq_id] = probs_to_intervals(smooth_probs(probs[s.seq_id], smooth), thr=thr,
                                             low_thr=max(0.05, thr - 0.2))
    gts = {s.seq_id: s.micro_intervals for s in samples}
    metrics = event_metrics(preds, gts, [s.seq_id for s in samples])
    matches = []
    for s in samples:
        _, _, _, mm = match_intervals(preds[s.seq_id], gts[s.seq_id])
        matches += mm
    metrics["boundary"] = boundary_errors(matches)
    return metrics, preds, probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window", type=int, default=49)
    parser.add_argument("--smooth", type=float, default=2.0)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    long_samples = load_long_samples()
    short_samples = load_short_samples(("train", "val"))
    folds = assign_folds(long_samples, args.folds, args.seed)
    for k, seqs in folds.items():
        print(f"fold {k}: {len(seqs)} seqs, micro={sum(len(s.micro_intervals) for s in seqs)}")

    all_preds: Dict[str, List[Tuple[int, int]]] = {}
    fold_results = []
    for k in range(args.folds):
        test_seq = folds[k]
        train_seq = [s for s in long_samples if s not in test_seq]
        val_seq = pick_val_sequences(train_seq, test_seq[0].subject if test_seq else "spNO.160")
        # 确保 val 里有 micro；若没有则从 train 里挑
        if sum(len(s.micro_intervals) for s in val_seq) == 0:
            val_seq = [s for s in train_seq if s.micro_intervals][:3]
        print(f"\n=== fold {k}: test={[s.seq_id for s in test_seq]} ===")
        model, best = train_model(train_seq, short_samples, val_seq, args.window, device, args)
        metrics, preds, probs = evaluate(model, test_seq, args.window, device, args.smooth, best[1])
        print(f"fold {k}: valF1={best[0]:.3f} thr={best[1]:.2f} testF1={metrics['f1']:.3f} "
              f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} tp={metrics['tp']} fp={metrics['fp']} fn={metrics['fn']}")
        all_preds.update(preds)
        fold_results.append({"fold": k, "test_sequences": [s.seq_id for s in test_seq],
                             "threshold": best[1], "val_f1": best[0], "test": metrics})
        torch.save({"state_dict": model.state_dict(), "window": args.window, "thr": best[1]},
                   CKPT / f"windowcnn_cv_fold{k}.pt")

    gts = {s.seq_id: s.micro_intervals for s in long_samples}
    overall = event_metrics(all_preds, gts, [s.seq_id for s in long_samples])
    matches = []
    for s in long_samples:
        _, _, _, mm = match_intervals(all_preds[s.seq_id], gts[s.seq_id])
        matches += mm
    overall["boundary"] = boundary_errors(matches)
    summary = {"folds": fold_results, "overall_cv": overall}
    (OUT / "cv_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "predictions_cv.json").write_text(json.dumps(
        {k: [[int(a), int(b)] for a, b in v] for k, v in all_preds.items()}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 5-fold CV overall ===")
    print(json.dumps(overall, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
