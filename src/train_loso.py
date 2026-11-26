"""训练/评测：基于 Part4 特征的窗口 CNN 做微表情帧级定位（LOSO）。"""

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
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import (  # noqa: E402
    CLASS_MACRO, CLASS_MICRO, CLASS_BG, SequenceSample,
    build_train_index, class_counts, load_long_samples, load_short_samples, make_window,
)
from models import WindowCNN  # noqa: E402
from postprocess import (  # noqa: E402
    boundary_errors, event_metrics, match_intervals, probs_to_intervals, smooth_probs,
)

ROOT = Path(r"D:\DS_Workspace\part5")
OUT = ROOT / "outputs"
CKPT = OUT / "checkpoints"
CKPT.mkdir(parents=True, exist_ok=True)


class WindowDataset(Dataset):
    def __init__(self, index: Sequence[Tuple[SequenceSample, int]], window: int, augment: bool = False):
        self.index = list(index)
        self.window = window
        self.augment = augment

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        sample, center = self.index[i]
        x = make_window(sample.x, center, self.window)
        y = int(sample.labels[center])
        if self.augment:
            x = x + np.random.normal(0, 0.05, size=x.shape).astype(np.float32)
            if random.random() < 0.05:
                x = x * 0.9
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(y, dtype=torch.long)


def pick_val_sequences(samples: List[SequenceSample], train_subject: str) -> List[SequenceSample]:
    """固定从训练被试里留 3 段做验证/阈值选择。"""
    pool = [s for s in samples if s.subject == train_subject]
    pool.sort(key=lambda s: s.seq_id)
    picks = [pool[i] for i in (1, 5, 9) if i < len(pool)]
    return picks


def infer_sequence(model: nn.Module, sample: SequenceSample, window: int, device: torch.device, batch: int = 1024) -> np.ndarray:
    model.eval()
    T = sample.total_frames
    chunks = []
    with torch.no_grad():
        for start in range(0, T, batch):
            idxs = range(start, min(T, start + batch))
            xs = np.stack([make_window(sample.x, t, window) for t in idxs])
            xb = torch.from_numpy(xs).to(device)
            logits = model(xb)
            probe = torch.softmax(logits, dim=1)[:, CLASS_MICRO].cpu().numpy()
            chunks.append(probe)
    return np.concatenate(chunks)


def predict_all(model, samples: Sequence[SequenceSample], window: int, device) -> Dict[str, np.ndarray]:
    return {s.seq_id: infer_sequence(model, s, window, device) for s in samples}


def tune_threshold(probs: Dict[str, np.ndarray], samples_by_id: Dict[str, SequenceSample], seq_ids: Sequence[str],
                   smooth: float) -> Tuple[float, Dict]:
    best = (-1.0, 0.5, {})
    gts = {sid: samples_by_id[sid].micro_intervals for sid in seq_ids}
    for thr in np.arange(0.10, 0.91, 0.05):
        preds = {}
        for sid in seq_ids:
            p = smooth_probs(probs[sid], smooth)
            preds[sid] = probs_to_intervals(p, thr=thr, low_thr=max(0.05, thr - 0.2), min_len=4, max_len=140)
        m = event_metrics(preds, gts, seq_ids)
        if m["f1"] > best[0]:
            best = (m["f1"], float(thr), m)
    return best[1], {"val_f1": best[0], "val_metrics": best[2]}


def evaluate_subject(model, test_samples: List[SequenceSample], window: int, device, smooth: float, thr: float):
    seq_ids = [s.seq_id for s in test_samples]
    probs = predict_all(model, test_samples, window, device)
    preds = {}
    for sid in seq_ids:
        p = smooth_probs(probs[sid], smooth)
        preds[sid] = probs_to_intervals(p, thr=thr, low_thr=max(0.05, thr - 0.2), min_len=4, max_len=140)
    gts = {s.seq_id: s.micro_intervals for s in test_samples}
    metrics = event_metrics(preds, gts, seq_ids)
    all_matches = []
    for sid in seq_ids:
        _, _, _, matches = match_intervals(preds[sid], gts[sid])
        all_matches += matches
    metrics["boundary"] = boundary_errors(all_matches)
    return metrics, preds, probs


def train_fold(train_subject: str, short_samples, long_samples, window: int, device, args):
    test_subject = "spNO.172" if train_subject == "spNO.160" else "spNO.160"
    train_long = [s for s in long_samples if s.subject == train_subject]
    test_long = [s for s in long_samples if s.subject == test_subject]
    val_long = pick_val_sequences(train_long, train_subject)
    train_long_fit = [s for s in train_long if s.seq_id not in {v.seq_id for v in val_long}]

    index = build_train_index(train_long_fit, short_samples, stride_bg=3, stride_macro=2, short_stride=2)
    counts = class_counts(index)
    print(f"[fold {train_subject}->{test_subject}] train index={len(index)} counts={counts}")
    # 类别权重（micro 加权）
    total = sum(counts.values())
    weights = {c: total / (3 * max(counts[c], 1)) for c in counts}
    weight_t = torch.tensor([weights[0], weights[1], weights[2]], dtype=torch.float32, device=device)

    ds = WindowDataset(index, window, augment=True)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)

    model = WindowCNN(in_channels=index[0][0].x.shape[1], num_classes=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    val_by_id = {s.seq_id: s for s in val_long}
    val_ids = [s.seq_id for s in val_long]
    best = {"f1": -1.0, "state": None, "thr": 0.5, "smooth": args.smooth}
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = nn.functional.cross_entropy(logits, yb, weight=weight_t, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += float(loss.item()) * len(yb)
        sched.step()
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_probs = predict_all(model, val_long, window, device)
            thr, info = tune_threshold(val_probs, val_by_id, val_ids, args.smooth)
            print(f"  epoch {epoch:03d} loss={total_loss / len(ds):.4f} val_f1={info['val_f1']:.4f} thr={thr:.2f}")
            if info["val_f1"] > best["f1"]:
                best = {"f1": info["val_f1"], "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "thr": thr, "smooth": args.smooth}
    model.load_state_dict(best["state"])
    torch.save({"state_dict": best["state"], "window": window, "thr": best["thr"], "smooth": best["smooth"]},
               CKPT / f"windowcnn_{train_subject}_to_{test_subject}.pt")
    metrics, preds, probs = evaluate_subject(model, test_long, window, device, args.smooth, best["thr"])
    print(f"  TEST {test_subject}: F1={metrics['f1']:.4f} P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
          f"tp={metrics['tp']} fp={metrics['fp']} fn={metrics['fn']} boundary={metrics['boundary']}")
    return {
        "train_subject": train_subject, "test_subject": test_subject,
        "val_f1": best["f1"], "threshold": best["thr"], "test": metrics,
        "counts": counts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window", type=int, default=49)
    parser.add_argument("--smooth", type=float, default=2.0)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", default="160,172")
    parser.add_argument("--no-short", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

    long_samples = load_long_samples()
    short_samples = [] if args.no_short else load_short_samples(("train", "val"))
    print(f"long={len(long_samples)} short={len(short_samples)}")

    results = []
    for tag in args.folds.split(","):
        subject = f"spNO.{tag.strip()}"
        results.append(train_fold(subject, short_samples, long_samples, args.window, device, args))

    summary = {"folds": results,
               "mean_test_f1": float(np.mean([r["test"]["f1"] for r in results]))}
    (OUT / "loso_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("mean test F1:", summary["mean_test_f1"])


if __name__ == "__main__":
    main()

