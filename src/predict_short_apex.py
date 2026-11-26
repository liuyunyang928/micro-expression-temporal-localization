"""短片段 apex 推理：输入 Part4 features.npz，输出预测顶点帧。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import normalize_features  # noqa: E402
from train_short_apex import ApexNet  # noqa: E402

ROOT = Path(r"D:\DS_Workspace\part5")
CKPT = ROOT / "outputs" / "checkpoints" / "apex_short_clip.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True, help="短片段 features.npz")
    parser.add_argument("--checkpoint", default=str(CKPT))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = ApexNet().to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    with np.load(args.features, allow_pickle=False) as d:
        x = normalize_features(np.asarray(d["features"]), np.asarray(d["valid_pair"]))
    T = x.shape[0]
    with torch.no_grad():
        logits = model(torch.from_numpy(x[None]).to(device))[0, :T]
        prob = torch.softmax(logits, dim=0)
        apex = int(torch.argmax(prob).item())
        conf = float(prob[apex].item())
    result = {"features": args.features, "T": T, "apex_pred": apex,
              "apex_rel": apex / max(T - 1, 1), "confidence": conf,
              "onset": 0, "offset": T - 1}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
