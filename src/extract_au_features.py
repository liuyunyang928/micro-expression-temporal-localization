"""用 Py-Feat (Detectorv2, 预训练 AU 模型) 对长视频对齐帧提取逐帧 AU 强度。

输入：D:\\MicroExpression\\outputs\\spotting\\{seq}\\frames\\*.jpg（256x256 对齐帧）
输出：D:\\DS_Workspace\\part5\\data\\au_features\\long\\{seq}.npz
      au [T,20], frame_idx, y, micro_intervals, macro_intervals
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(r"D:\DS_Workspace\part5")
FRAME_ROOT = Path(r"D:\MicroExpression\outputs\spotting")
FEAT_ROOT = ROOT / "data" / "long_features" / "spotting"
LABELS = ROOT / "data" / "labels"
OUT = ROOT / "data" / "au_features" / "long"
OUT.mkdir(parents=True, exist_ok=True)

sys.stdout.reconfigure(encoding="utf-8")
from feat import Detectorv2  # noqa: E402


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
    detector = Detectorv2(device=device)
    detector.eval()
    events = pd.read_csv(LABELS / "long_events.csv")
    seqs = sorted([p.name for p in FRAME_ROOT.iterdir() if p.is_dir() and (p / "frames").is_dir()])
    print("sequences", len(seqs), flush=True)
    for si, seq in enumerate(seqs, 1):
        if (OUT / f'{seq}.npz').is_file():
            print(f'[{si}/{len(seqs)}] {seq} exists, skip', flush=True)
            continue
        frame_dir = FRAME_ROOT / seq / "frames"
        paths = sorted(frame_dir.glob("*.jpg"))
        with np.load(FEAT_ROOT / seq / "features.npz", allow_pickle=False) as d:
            jpg_name = [str(x) for x in d["jpg_name"]]
        T = len(paths)
        assert T == len(jpg_name), f"{seq}: frames {T} != features {len(jpg_name)}"
        jpg2idx = {j: i for i, j in enumerate(jpg_name)}
        au = np.full((T, 20), np.nan, dtype=np.float32)
        au_cols = None
        for st in range(0, T, 64):
            batch = [str(p) for p in paths[st:st + 64]]
            fex = detector.detect(batch, data_type="image", batch_size=64, progress_bar=False)
            cols = [c for c in fex.columns if c.startswith("AU") and c[2:].isdigit()]
            au_cols = cols
            vals = fex[cols].to_numpy(np.float32)
            n = min(len(vals), T - st)
            au[st:st + n] = vals[:n]
            if (st // 64) % 5 == 0:
                print(f"  {seq} {st + n}/{T}", flush=True)
        # 缺失 AU 用 0（极少数检测失败帧）
        au = np.nan_to_num(au, nan=0.0)
        ev = events[events.sequence_id == seq]
        micro, macro = [], []
        for _, e in ev.iterrows():
            a = jpg2idx.get(f"{int(round(float(e.onset_jpg)))}.jpg")
            b = jpg2idx.get(f"{int(round(float(e.offset_jpg)))}.jpg")
            if a is None or b is None or b <= a:
                continue
            (micro if e.event_type == "micro" else macro).append((a, b))
        y = np.zeros(T, dtype=np.int64)
        for a, b in macro:
            y[a:b + 1] = 2
        for a, b in micro:
            y[a:b + 1] = 1
        np.savez_compressed(OUT / f"{seq}.npz", au=au, au_cols=np.array(au_cols),
                            frame_idx=np.arange(T, dtype=np.int64), y=y,
                            micro_intervals=np.array(micro, dtype=np.int64).reshape(-1, 2),
                            macro_intervals=np.array(macro, dtype=np.int64).reshape(-1, 2))
        print(f"[{si}/{len(seqs)}] {seq} T={T} AU cols={len(au_cols)}", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()

