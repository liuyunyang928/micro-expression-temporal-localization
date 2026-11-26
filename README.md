# CASME3 Part A — 微表情时间定位（Part 5）

本项目是课程六人小组中「成员5：微表情时间定位」的代码与实验结果汇总。

> **重要：仓库不包含任何原始数据、ROI 图像、人脸帧或数据集压缩包。**
> CASME3 / CAS(ME)³ 受数据许可与隐私约束，数据需从官方渠道申请；本仓库只放代码、指标、预测 JSON 和模型权重。

## 1. 当前状态

| 任务 | 数据 | 结果 | 状态 |
| --- | --- | --- | --- |
| 短片段 apex（顶点帧）定位 | 697 段 / 88 名被试，官方 62/13/13 被试划分 | test MAE **1.89 帧**，中位 1 帧，±2 帧 **73.1%** | ✅ 可用 |
| 长视频 onset/apex/offset spotting | 26 段 / 2 名被试，67 微表情 + 146 宏表情 | 最好 F1@IoU0.5 **0.176**（预训练 AU 特征） | ⚠️ 有提升但不可用 |

**长视频 spotting 仍是瓶颈**：数据只有 2 名被试、67 个微表情事件；17 维 Part4 特征的帧级 AUC≈0.50，即使换成预训练 AU 特征，F1 也只从 0.005–0.03 提升到 0.176，远低于可用水平（0.5+）。

## 2. 数据条件

- 长视频：26 段，**2 名被试**（spNO.160 / spNO.172），73,565 帧；67 个微表情 + 146 个宏表情。
- 短片段：697 段，**88 名被试**，20,922 帧；每段是 onset..offset 精确裁剪。
  - 官方划分：train 474 段 / 62 人；val 119 段 / 13 人；test 104 段 / 13 人。
  - 短片段中 onset==0、offset==T-1，因此短片段层主要评测 **apex** 定位。

## 3. 方法概览

```text
src/
├─ data.py                     # Part4 特征读取/归一化/帧级标签/窗口采样
├─ models.py                   # WindowCNN + MS-TCN
├─ postprocess.py              # 概率平滑、区间生成、IoU@0.5、边界误差
├─ rule_baseline.py            # 规则阈值基线
├─ train_loso.py               # 跨被试 LOSO
├─ train_cv.py                 # 按序列 5 折 CV
├─ train_short_apex.py         # 短片段 apex 热图模型（ApexNet）
├─ predict_short_apex.py       # 短片段 apex 推理入口
├─ appearance.py               # ROI 外观变化分数
├─ make_diff_maps.py           # 外观差分图
├─ make_flow_maps.py           # Farneback 光流图
├─ train_diffcnn.py            # 外观差分图 + 时空 CNN
├─ train_handcrafted.py        # 外观+光流手工特征 + HistGradientBoosting
├─ extract_au_features.py      # Py-Feat 预训练模型提取 20 AU
├─ train_au.py                 # AU 特征 + HistGradientBoosting（长视频最好结果）
└─ train_au_plus.py            # AU + 外观/光流联合
```

**主结果来源：**

- 短片段 apex：`train_short_apex.py` / `apex_short_clip.pt`
- 长视频最好结果：`extract_au_features.py` + `train_au.py`（Py-Feat Detectorv2，20 AU）
- 长视频对照：`train_diffcnn.py`（外观差分图）、`train_handcrafted.py`（外观+光流）、`rule_baseline.py`、`train_loso.py`、`train_cv.py`

## 4. 结果

### 4.1 短片段 apex（ApexNet，Part4 特征）

| 指标 | val（13 名未见被试，119 段） | test（13 名未见被试，104 段） |
| --- | ---: | ---: |
| apex MAE | 1.50 帧 | **1.89 帧**（基线 3.06） |
| 中位误差 | 1 帧 | **1 帧** |
| ±2 帧命中率 | 82.4% | **73.1%** |
| ±10% 时长命中率 | 64.7% | **65.4%** |

### 4.2 长视频 spotting（26 段 / 2 名被试）

| 方法 | F1@IoU0.5 |
| --- | ---: |
| Part4 原 17 维特征 + 规则 / WindowCNN | 0.005–0.03 |
| ROI 外观差分图 + DiffCNN | 0.058 |
| 外观差分 + Farneback 光流 59 维 + HGB | 0.067 |
| **Py-Feat 20 AU + HGB（最好）** | **0.176**（P=0.174, R=0.179, tp=12, fp=57, fn=55） |
| AU + 外观/光流联合 | 0.163（未超过纯 AU） |
| Part2 5 点 landmark 轨迹 | 0.015 |

AU 模型 5 折 test F1：0.000 / 0.211 / 0.324 / 0.113 / 0.154；最好单折序列 `spNO.160_h` 达到 0.545，但 `spNO.172` 序列大多为 0。

### 4.3 为什么长视频仍然不行

- 长视频只有 **2 名被试、67 个微表情事件**；微表情帧约占 1–2%，背景大量未标注动作；
- Part4 的 17 维固定 ROI 特征对「微表情/宏表情 vs 背景」的帧级 AUC 都只有 **≈0.50**；
- 换成 ROI 外观差分/光流后 AUC 提升到 0.65–0.76，但事件级 F1 仍低；
- 预训练 AU 特征把 F1 提到 0.176，说明“预训练+更强特征”方向有效，但目标域标注太少，仍无法到可用精度；
- 26 段/2 人的评测无法支撑“跨被试泛化”的结论。

## 5. 复现

### 环境

- Python 3.11
- PyTorch 2.6.0+cu124（RTX 4060）
- numpy / pandas / scipy / scikit-learn / opencv-python
- Py-Feat 2.1.5（仅 AU 特征提取需要）

```powershell
pip install -r requirements.txt
```

> 脚本中的路径来自原始工作区 `D:\DS_Workspace\part5`，复现时请先把各脚本顶部的 `ROOT` / 数据目录改成你的本地路径。仓库不包含 `data/` 下的特征与图像。

### 数据准备（不随仓库提供）

需要从官方申请 CASME3 / CAS(ME)³，并自行生成：

- `data/long_features/spotting/{seq}/features.npz`：Part4 长视频特征
- `data/short_features/classification/{split}/{label}/{sample}/features.npz`：Part4 短片段特征
- `data/labels/`：`long_events.csv`、`classification.csv`、`long_sequences.csv` 等
- 若复现 AU 结果：`data/au_features/long/{seq}.npz`（由 `src/extract_au_features.py` 生成）
- 若复现外观/光流结果：ROI 图像经 `make_diff_maps.py` / `make_flow_maps.py` 生成 `data/diff_maps`、`data/flow_maps`

### 主要命令

```powershell
python src\train_short_apex.py --epochs 24
python src\predict_short_apex.py --features path\to\features.npz

python src\extract_au_features.py
python src\train_au.py

python src\rule_baseline.py
python src\train_loso.py
python src\train_cv.py
python src\train_diffcnn.py --epochs 6 --folds 5
python src\train_handcrafted.py
```

## 6. 产物

| 路径 | 内容 |
| --- | --- |
| `outputs/checkpoints/apex_short_clip.pt` | 短片段 apex 模型 |
| `outputs/checkpoints/diffcnn_fold*.pt` | 外观差分图 DiffCNN 5 折权重 |
| `outputs/metrics/short_apex_metrics.json` | 短片段 apex 指标 |
| `outputs/metrics/predictions_short_apex_test.json` | 短片段 test 预测 |
| `outputs/metrics/au_cv.json` | 长视频 AU 最佳结果 |
| `outputs/metrics/au_plus_cv.json` | AU+外观/光流联合 |
| `outputs/metrics/diffcnn_cv.json` | 外观差分图结果 |
| `outputs/metrics/handcrafted_cv.json` | 外观+光流手工特征结果 |
| `outputs/metrics/loso_summary.json` / `cv_summary.json` | 早期跨被试/5 折对照 |
| `outputs/metrics/predictions_diffcnn_cv.json` | DiffCNN 长视频预测（仅供对照，精度低） |
| `PART5_REPORT.md` | 完整实验报告 |
| `docs/interface_for_member6.md` | 给成员6 / 系统集成接口说明 |

## 7. 给成员6 的接口

短片段 apex：

```powershell
python src\predict_short_apex.py --features <短片段 features.npz>
```

输出 `apex_pred`（0 基帧索引）、`T`、`onset=0`、`offset=T-1`、`confidence`。

长视频预测 JSON 格式见 `docs/interface_for_member6.md`，字段为 `[onset_frame, offset_frame]`（闭区间，序列内 0 基索引）。**长视频预测当前不可作为最终精度使用，只能作为候选段/联调演示。**

## 8. 已知限制与后续

1. **长视频数据不足**：26 段 / 2 名被试 / 67 个微表情事件；需要更多长视频事件标注或更多被试。
2. **Part4 17 维特征信息不足**：帧级 AUC≈0.50；建议 Part4 增加外观变化、空间光流分布、光学应变、方向熵、全局运动补偿等。
3. **预训练 AU 特征有效但不够**：把长视频 F1 从 0.067 提到 0.176，但只有 2 名被试，仍无法到 0.5+。
4. 后续可尝试：
   - 用 CAS(ME)² / CAS(ME)³ / SAMM-LV / SMIC-E-long 的授权数据扩展；
   - AU 特征 + 时序 TCN / 伪标签自训练；
   - 用完整 ROI 光流图 + 视频预训练模型。

## 9. 数据与许可声明

- 本仓库**不包含** CASME3 / CAS(ME)³ 的任何原始视频、图像或压缩包；
- 数据集版权与许可归原数据发布方所有，使用需遵守其 License；
- 仓库中的模型权重/指标仅用于课程研究与复现，不构成对数据集的分发。
