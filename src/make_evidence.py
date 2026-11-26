"""汇总证据：把本次 Part5 实验的关键数值写成 JSON（供报告引用）。"""

import json
from pathlib import Path

OUT = Path(r"D:\DS_Workspace\part5\outputs")
cv = json.loads((OUT / "cv_summary.json").read_text(encoding="utf-8"))
rule = json.loads((OUT / "rule_baseline.json").read_text(encoding="utf-8"))
evidence = {
    "data": {
        "long_sequences": 26,
        "long_frames": 73565,
        "micro_events": 67,
        "macro_events": 146,
        "micro_duration_frames": {"min": 8, "median": 16, "max": 64},
        "short_clips_train_val": 593,
        "short_clips_test": 104,
    },
    "oracle": {
        "note": "用真实 apex 生成区间，mag_p95 信号，IoU>=0.5",
        "hit": 27, "total": 67, "rate": round(27 / 67, 4),
    },
    "simple_feature_auc": {
        "micro_vs_background": 0.5045,
        "macro_vs_background": 0.5027,
        "any_expression_vs_background": 0.5045,
        "micro_vs_macro": 0.5268,
    },
    "rule_baseline": rule,
    "window_cnn_5fold_cv": {
        "f1": cv["overall_cv"]["f1"],
        "precision": cv["overall_cv"]["precision"],
        "recall": cv["overall_cv"]["recall"],
        "tp": cv["overall_cv"]["tp"],
        "fp": cv["overall_cv"]["fp"],
        "fn": cv["overall_cv"]["fn"],
    },
    "conclusion": "Part4 的 17 维固定 ROI 光流统计特征对微表情/宏表情 vs 背景的帧级可分性接近随机（AUC≈0.50），"
                  "导致规则基线与时序 CNN 均无法得到可用定位 F1；瓶颈在上游特征表达，而非第五步代码。",
}
(OUT / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(evidence, ensure_ascii=False, indent=2))
