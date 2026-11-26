"""单序列推理：加载 checkpoint，对 features.npz 输出微表情候选区间。

（当前模型受上游特征限制，结果仅作流程演示，不代表可用精度。）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import SequenceSample, normalize_features  # noqa: E402
from models import WindowCNN  # noqa: E402
from postprocess import probs_to_intervals, smooth_probs  # noqa: E402
from train_loso import infer_sequence  # noqa: E402


def load_feature_file(path: Path) -> SequenceSample:
    with np.load(path, allow_pickle=False) as d:
        features = np.asarray(d["features"])
        valid_pair = np.asarray(d["valid_pair"])
        jpg_name = np.asarray(d["jpg_name"])
    x = normalize_features(features, valid_pair)
    T = x.shape[0]
    return SequenceSample(
        seq_id=path.parent.name, subject="unknown", kind="infer",
        x=x, labels=np.zeros(T, dtype=np.int64), total_frames=T,
        micro_intervals=[], macro_intervals=[], apex_frames=[], meta={"jpg_name": jpg_name},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True, help="features.npz 路径")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None, help="输出 JSON")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = WindowCNN(in_channels=72, num_classes=3).to(device)
    model.load_state_dict(ck["state_dict"])
    sample = load_feature_file(Path(args.features))
    prob = infer_sequence(model, sample, ck.get("window", 49), device)
    intervals = probs_to_intervals(smooth_probs(prob, ck.get("smooth", 2.0)), thr=ck.get("thr", 0.5),
                                   low_thr=max(0.05, ck.get("thr", 0.5) - 0.2))
    result = {
        "features": str(args.features),
        "checkpoint": str(args.checkpoint),
        "threshold": ck.get("thr"),
        "intervals": [[int(a), int(b)] for a, b in intervals],
        "note": "模型受上游特征限制，仅供流程演示",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
