# Part 5 实验报告：微表情时间定位（CASME3 Part A）

- 日期：2026-11-26
- 目标：在 26 段长视频上定位微表情 onset/apex/offset，评价定位误差
- 输入：Part 4 固定 4 ROI × 17 维光流特征（`[T,4,18]`，speed_mean 不可用）
- 标签：`long_events.csv`（67 micro + 146 macro），短片段 697 段（593 段 train/val 可用于训练）

## 1. 实现内容

- `data.py`：特征读取、按序列 median-MAD 归一化、帧级标签、滑窗采样（short clip 作为跨被试正样本）
- `models.py`：WindowCNN（帧中心分类）与 MS-TCN（全序列逐帧分割）
- `postprocess.py`：概率平滑、阈值 + 区域生长成区间、IoU@0.5 事件级匹配、边界 MAE
- `train_loso.py`：跨被试 LOSO（训练 spNO.160 → 测试 spNO.172，反向同理）
- `train_cv.py`：按序列分组的 5 折交叉验证
- `rule_baseline.py`：规则阈值基线（多特征、平滑、阈值区间）
- `predict.py`：单 `features.npz` 推理接口

## 2. 实验结果

### 2.1 规则基线

| 设置 | test F1 | precision | recall |
| --- | ---: | ---: | ---: |
| 160→172（mag_p95，sigma=3，thr=0.50） | 0.0056 | 0.0028 | 0.200 |
| 172→160（mag_p95，sigma=3，thr=0.35） | 0.0294 | 0.0161 | 0.175 |

### 2.2 学习的时序模型（WindowCNN，GPU RTX 4060）

| 设置 | F1 | P | R | tp/fp/fn |
| --- | ---: | ---: | ---: | ---: |
| 跨被试 LOSO（2 折平均） | 0.000 | 0.000 | 0.000 | 0/0/67 |
| 按序列 5 折 CV | 0.0053 | 0.0033 | 0.0149 | 1/306/66 |

模型在训练被试上能拟合（AUC 0.94），但**跨被试测试 AUC 仅 0.49–0.53**；5 折 CV 也不能泛化到未见序列。

### 2.3 为什么模型不可能做好：特征本身不可分

| 判别任务（帧级） | AUC |
| --- | ---: |
| micro vs background | 0.5045 |
| macro vs background | 0.5027 |
| any expression vs background | 0.5045 |
| micro vs macro | 0.5268 |

> 换用 rolling 窗口（5–81 帧）聚合、去除鼻部全局运动、时间差分后，AUC 最高也只到 **0.57**。

### 2.4 上限检查

- 67 个 micro 区间中，**66/67 存在局部峰**（候选生成容易）
- 用**真实 apex** 生成区间，IoU≥0.5 只有 **27/67（40%）**
- 直接对 ROI 原图做帧差，mouth/brow 的帧级 AUC 仅 **0.50–0.62**

### 2.5 外观基线（ROI 图像，已实现）

把 Part 3 的 ROI 图像解出（377k 张 PNG），对每段算"相对该段中性参考脸（逐像素中值）的外观变化"：

| 分数 | 帧级 AUC（26 段平均 / pooled） |
| --- | --- |
| brow 外观变化 | 0.661 / **0.756** |
| expr（mouth+brow 取最大） | 0.637 / **0.739** |
| mouth 外观变化 | 0.603 / 0.649 |

说明信息确实存在于 ROI 图像里（明显高于 17 维特征的 0.50），但简单阈值仍不够：
- 5 折阈值检测 F1 = **0.011**（tp=1, fp=118, fn=66）
- 每序列 oracle 阈值 F1 平均也只有 **0.062**

→ **需要"外观/帧差图 + 学习模型"**（CNN+TCN），而不是手工阈值；这也是下一步的主要工作。

## 3. 结论

**Part 4 交付的 17 维固定 ROI 光流统计特征，对 "微表情/宏表情 vs 背景" 的帧级可分性接近随机（AUC≈0.50）。** 在这种输入上，规则、窗口 CNN、MS-TCN、5 折 CV 都无法得到可用的定位 F1；这不是第五步代码或调参的问题，而是特征表达不足。

可能的原因（需上游共同确认）：
1. 4 个 ROI 的统计量（均值/方差/分位数）丢掉了空间与局部运动信息；
2. 对齐后的 ROI 可能包含眼镜/头发/背景边缘，干扰光流；
3. 部分标注事件在 ROI 内运动非常微弱，或与帧号/对齐存在未发现的不一致；
4. 只有两名被试的长视频，跨被试泛化本身极难。

## 4. 建议

**推荐 A：改用 ROI 图像 + 时空模型（最有效）**
3号 ROI 图像包（3.75GB）中包含每帧 4 个对齐 ROI 的 PNG；可：
- 用 ROI 图像帧差/光流图训练 2D CNN + TCN（TWNet/LGSNet 思路）；
- 或先用 CNN 提取每帧 4 ROI 的深度特征，再训练时序定位模型；
- 同一训练流程可直接复用本目录的 `data/models/postprocess`。

**推荐 B：请 4 号补特征**
在每个 ROI 上增加：光流空间分布、optical strain、发散/旋度、方向熵、ROI 内运动区域占比、相对鼻部的全局运动补偿、静态纹理变化等。

**推荐 C：重新复核数据**
1/3/4 号共同检查 67 个 micro 事件的帧号、ROI 覆盖与对齐质量（尤其 `spNO.160_a`、`spNO.160_b` 等宏表情表现也不明显的序列）。

## 5. 复现

```powershell
cd D:\DS_Workspace\part5
python src\rule_baseline.py
python src\train_loso.py          # 跨被试 LOSO
python src\train_cv.py            # 5 折 CV
python src\make_evidence.py       # 汇总 outputs/evidence.json
```

产物：`outputs/loso_summary.json`、`outputs/cv_summary.json`、`outputs/evidence.json`、`outputs/checkpoints/*.pt`、`outputs/predictions_cv.json`。

> 本次实验只读使用 Part 1–4 文件；所有新增文件在 `D:\DS_Workspace\part5`。

## 2.6 外观差分图 + 时空 CNN（已验证，当前最佳）

把每段 ROI 图像相对"该段中值参考脸"的差分图 resized 到 32×32，输入小 CNN（每帧 4 通道）+ 1D 时间卷积，做帧级 3 类分类（bg/micro/macro）。

| 设置 | 结果 |
| --- | --- |
| 5 折 CV（6 epochs/fold，RTX 4060） | F1 = **0.058**（P=0.057, R=0.060, tp=4, fp=66, fn=63） |
| 最好单折 | val F1 0.286；test F1 0.154 |
| 逐序列归一化/峰值窗口后处理 | F1 0.028–0.033（未超过阈值版本） |

这比 17 维特征（F1≈0.005）与规则基线（≈0.006–0.029）好，但仍远低于可用水平；瓶颈仍是数据/特征与只有 2 名被试的评估条件。

产物：`outputs/diffcnn_cv.json`、`outputs/predictions_diffcnn_cv.json`、`outputs/checkpoints/diffcnn_fold*.pt`、`data/diff_maps/`。

## 2.7 结论（更新）

- 17 维固定 ROI 光流特征：帧级 AUC≈0.50，不可用；
- ROI 外观差分图：AUC 明显提升（pooled 0.65–0.76），DiffCNN 5 折 F1≈0.058，是目前最好的结果；
- 若要达到课程/验收可用精度，建议继续投入"外观差分图/光流图 + 更强时空模型"，或请 4 号重做特征；仅靠现有 17 维特征无法解决。

## 附录：短片段 apex 定位结果（697 段 / 88 被试）

- 模型：ApexNet（Part4 特征 1D 时序 CNN，每帧输出 apex 分数，argmax 为顶点）
- 官方被试划分：train 474 段 / 62 人；val 119 段 / 13 人；test 104 段 / 13 人
- test：MAE **1.89 帧**（中位 1 帧），±2 帧 **73.1%**，±10% 时长 **65.4%**；基线 0.3T MAE 3.06
- val：MAE 1.50 帧，±2 帧 82.4%
- 产物：`outputs/checkpoints/apex_short_clip.pt`、`outputs/short_apex_metrics.json`、`outputs/predictions_short_apex_test.json`

长视频 spotting 最好 F1 仍为 0.058（DiffCNN），详见正文；两者均已在 `README.md` 汇总。

## 附录 2：按"重做 4 号特征"路线的最新实验结果（2026-11-26）

用 Part3 ROI 图像重新构造特征，替代 4 号 17 维统计量：

1. 外观差分图（相对中性参考脸，4 ROI ×32×32）→ DiffCNN：5 折 F1 **0.058**
2. 外观差分 + Farneback 光流（mag/fx/fy 图）的 59 维手工特征 + HistGradientBoosting：5 折 F1 **0.067**（P=0.045, R=0.134, tp=9, fp=192, fn=58）
3. 原 4 号 17 维特征 + 规则/WindowCNN：F1 0.005–0.03

结论：**重做特征后长视频 F1 从 0.005–0.03 提到 0.067，方向正确但仍是不可用水平**；主要限制仍是长视频只有 67 个微表情 / 2 名被试、且背景里存在大量未标注动作。

相关脚本：`src/make_flow_maps.py`、`src/train_handcrafted.py`、`src/train_diffcnn.py`；
产物：`outputs/handcrafted_cv.json`、`outputs/diffcnn_cv.json`、`data/flow_maps/`、`data/diff_maps/`。

## 附录 3：预训练 AU 模型（Py-Feat）长视频实验结果

用 Py-Feat 的预训练面部行为模型（Detectorv2，20 个 AU）对 26 段长视频的 73,565 帧逐帧提取 AU 强度，再用 HistGradientBoosting 做 5 折序列 CV：

| 方法 | F1@IoU0.5 |
| --- | ---: |
| 4号原 17 维特征 | 0.005–0.03 |
| 外观差分 + Farneback 光流（手工特征） | 0.067 |
| **Py-Feat AU 特征（20 AU + 速度/加速度/时序上下文）** | **0.176**（P=0.174, R=0.179, tp=12, fp=57, fn=55） |
| AU + 外观/光流联合 | 0.163（未超过纯 AU） |
| Part2 5 点 landmark 轨迹 | 0.015 |

各折 test F1：0.000 / 0.211 / 0.324 / 0.113 / 0.154；说明 AU 确实带来了明显提升（约 2.6 倍），但 fold 间波动很大，仍远低于可用水平。

产物：`data/au_features/long/*.npz`、`src/extract_au_features.py`、`src/train_au.py`、`outputs/au_cv.json`。
