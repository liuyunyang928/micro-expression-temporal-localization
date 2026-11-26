"""导出 DiffCNN 5 折 CV 的预测区间（供成员6/后续分析使用）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from postprocess import event_metrics, probs_to_intervals, smooth_probs  # noqa: E402
from train_diffcnn import DiffCNN, assign_folds, infer_probs, load_maps  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
OUT = ROOT / "outputs"
CKPT = OUT / "checkpoints"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    longs = load_maps(ROOT / "data" / "diff_maps" / "long")
    seq_ids = sorted(longs.keys())
    folds = assign_folds(seq_ids, 5)
    preds = {}
    for k in range(5):
        ck = torch.load(CKPT / f"diffcnn_fold{k}.pt", map_location=DEVICE, weights_only=False)
        model = DiffCNN(window=ck["window"]).to(DEVICE)
        model.load_state_dict(ck["state_dict"])
        for sid in folds[k]:
            p = infer_probs(model, longs[sid]["maps"], ck["window"], DEVICE)
            preds[sid] = probs_to_intervals(smooth_probs(p, 2.0), thr=ck["thr"],
                                            low_thr=max(0.05, ck["thr"] - 0.2))
    gts = {sid: [tuple(x) for x in longs[sid]["micro_intervals"].tolist()] for sid in seq_ids}
    m = event_metrics(preds, gts, seq_ids)
    result = {
        "model": "DiffCNN (ROI appearance-difference maps, 5-fold CV)",
        "note": "帧索引为序列内 0 基索引；IoU@0.5 事件级指标仍很低，见 report.md",
        "metrics": {k: m[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")},
        "predictions": {sid: [[int(a), int(b)] for a, b in v] for sid, v in preds.items()},
    }
    (OUT / "predictions_diffcnn_cv.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: m[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
