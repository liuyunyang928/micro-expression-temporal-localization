# Part 5 → 成员6 / 系统集成接口说明

> 状态（2026-11-26）：**流程可跑通，精度不可用于最终验收**。
> 当前最佳：DiffCNN（ROI 外观差分图）5 折 CV 事件级 **F1≈0.058**；
> 规则 / 17 维光流特征模型 F1≈0.005–0.03。原因与证据见 `report.md` / `outputs/evidence.json`。

## 1. 输出文件

| 文件 | 说明 |
| --- | --- |
| `outputs/predictions_diffcnn_cv.json` | DiffCNN 5 折 CV 对 26 段长视频的预测区间 |
| `outputs/predictions_cv.json` | 基于 17 维特征 WindowCNN 的 5 折 CV 预测（对照） |
| `outputs/loso_summary.json` / `outputs/cv_summary.json` | 跨被试 / 5 折评估指标 |
| `outputs/checkpoints/*.pt` | 各 fold 模型权重（WindowCNN / DiffCNN） |

### 预测 JSON 格式

```json
{
  "model": "DiffCNN (...)",
  "metrics": {"precision": 0.057, "recall": 0.06, "f1": 0.058, "tp": 4, "fp": 66, "fn": 63},
  "predictions": {
    "spNO.160_a": [[12, 35], [220, 245]],
    "spNO.160_b": [[100, 118]]
  }
}
```

- 每个区间为 `[onset_frame_idx, offset_frame_idx]`，**闭区间**
- `frame_idx` 是**该序列内 0 基帧索引**（与 `features.npz` 的 `frame_index` 一致）
- 若需要原 JPG 名：`features.npz` 中有 `frame_index` 与 `jpg_name` 的对应；标注 `long_events.csv` 使用 `onset_jpg/apex_jpg/offset_jpg`（原始 JPG 号），两者**不能直接互换**，需用 `jpg_name` 映射
- 当前预测**不包含 apex**；如需 apex，可取区间内特征/外观分数峰值近似，或后续训练 apex 回归头

## 2. 代码入口

```powershell
cd D:\DS_Workspace\part5

# 17 维特征模型：对单个 features.npz 推理
python src\predict.py --features <features.npz> --checkpoint outputs\checkpoints\windowcnn_cv_fold0.pt

# DiffCNN：重新导出 5 折 CV 预测
python src\export_diffcnn_predictions.py

# 重新训练
python src\train_diffcnn.py --epochs 6 --folds 5
python src\train_cv.py --epochs 12 --eval-every 3
```

## 3. 与成员6 的衔接建议

1. **当前只建议用于联调/演示**：把 `predictions_diffcnn_cv.json` 当候选段，人工或分类模型确认后再展示；不要把它当作最终定位精度。
2. 若成员6 需要"候选段 + 置信度"，可以：
   - 对每个预测区间，取该区间内 DiffCNN 的 micro 概率均值/峰值作为 confidence（需要扩展 `export_diffcnn_predictions.py` 保存概率）；
   - 或直接调用 `infer_probs` 拿逐帧概率。
3. 若上游 4号补了更好的特征 / 或者允许用 ROI 图像重训，接口 JSON 格式可以保持不变，只替换模型与 `predictions_*.json`。
4. 时间单位：数据集导出口径为 30 fps（仅预览口径，原始采集帧率未确认）；事件区间请按**帧**使用，不要直接当秒。

## 4. 已知问题（必须写进系统说明）

- 67 个微表情事件的帧级可分性极低（17 维特征 AUC≈0.50；ROI 外观 AUC≈0.65–0.76），当前 F1 远低于可用水平；
- 只有 2 名被试的 26 段长视频，不能据此声称泛化性能；
- `spNO.40_j_1016` 等失效样本、嘴部无效 ROI、重复帧等需要在展示时标注。

## 5. 短片段 apex 推理接口（可用）

```powershell
python src/predict_short_apex.py --features <短片段 features.npz>
```

输出：

```json
{"T": 20, "apex_pred": 9, "apex_rel": 0.47, "confidence": 0.96, "onset": 0, "offset": 19}
```

- `onset`/`offset` 在短片段中恒为 0 / T-1（短片段就是 onset..offset 精确裁剪）
- 长视频候选段仍见上文 JSON 格式；长视频精度有限，需注明
