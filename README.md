# 前臂到腕部 sEMG 迁移识别

这是一个面向论文实验的 PyTorch 基线工程。模型名暂定为 **CS-TransNet**
（Channel-Set Transfer Network）。它解决的不是普通的同分布分类，而是：

- 源域：样本较多、有标签的前臂 sEMG；
- 目标域：样本很少的腕部 sEMG；
- 两个域允许电极数量不同、位置不同；
- 腕部数据可以完全无标签，也可以只有少量有标签样本；
- 两个域必须使用相同的手势标签集合，或先取标签集合的交集。

这里的模型是可运行研究原型，不应在没有真实数据对比和消融实验时直接宣称为
“新方法”或“优于现有方法”。

## 模型结构

```text
每个电极的原始窗口 [B, C, T]
    |
    +-- 共享多尺度时间卷积 (3/9/21 点卷积 + 扩张残差卷积)
    |       对每个电极共享权重，因此 C_source 可以不等于 C_target
    |
    +-- 电极坐标编码（可选）
    |
    +-- Channel-Set Transformer
    |       在每个时间块内建模电极关系，再用注意力池化为通道无关表示
    |
    +-- Temporal Transformer + 注意力池化
    |
    +-- 手势分类器
    |
    +-- 条件域判别器（CDAN + Gradient Reversal）
```

总训练目标为：

```text
L = L_source_ce + lambda_t * L_target_ce
    + ramp * (
        lambda_d * L_cdan
        + lambda_c * L_coral
        + lambda_u * L_consistency
        + lambda_p * L_prototype
        + lambda_i * L_information
      )
```

- `L_cdan`：联合对齐特征和类别预测，避免把不同手势的分布盲目混在一起。
- `L_coral`：对齐源域和目标域的二阶统计量，作为稳定的非对抗约束。
- `L_consistency`：高置信度腕部伪标签在强、弱增强下保持一致。
- `L_prototype`：将腕部样本拉向由前臂有标签样本维护的 EMA 类中心。
- `L_information`：提高单样本置信度，同时阻止所有腕部样本坍缩到一个类别。

## 数据格式

每个文件为一个 `.npz`：

```python
np.savez_compressed(
    "source_train.npz",
    x=x.astype("float32"),       # [窗口数, 电极数, 每窗口采样点数]
    y=y.astype("int64"),         # [窗口数]，类别从 0 开始
    coords=coords.astype("float32")  # 可选，[电极数, 2]
)
```

目标训练集中，无标签窗口的 `y` 设为 `-1`。如果整个目标训练集都无标签，
也可以省略 `y`。验证集和测试集必须有标签。前臂与腕部可以有不同的通道数，
但建议统一采样率；窗口采样点数也建议一致，便于公平比较。

推荐预处理起点：

- 带通：`20-450 Hz`，工频陷波按采集地使用 `50 Hz` 或 `60 Hz`；
- 统一重采样到 `1000 Hz`；
- 窗长 `200-256 ms`，步长 `50 ms`；
- 切窗前划分受试者、采集日和试次，不能先切窗再随机划分；
- 所有模型使用完全相同的滤波、切窗和归一化流程。

网络内部会逐通道去直流，并用整个窗口的 RMS 缩放，保留通道间幅值比例。

## 运行

环境要求 Python 3.10+：

```powershell
cd C:\Users\shge\wrist-emg-transfer
python -m pip install -e .
python scripts\make_synthetic.py
python -m unittest discover -s tests
python -m wrist_transfer.train --config configs\smoke.json
```

真实数据准备好后，修改 `configs/example.json` 中的数据路径、`num_classes`
和输出路径：

```powershell
python -m wrist_transfer.train --config configs\example.json
```

训练输出包括：

- `best.pt`：按验证集 macro-F1 选择的模型；
- `history.jsonl`：每轮各项损失、伪标签采用率和验证指标；
- `test_metrics.json`：腕部测试集 accuracy、balanced accuracy 和 macro-F1。

## 无监督与少样本设置

严格无监督域适应（UDA）：

- `target_train.npz` 中所有标签设为 `-1`；
- 配置中设 `"selection_domain": "source"`；
- 提供 `source_val.npz`，不能用腕部验证标签选轮数或调超参数；
- 腕部标签只在最终测试时打开。

少样本域适应：

- 每类从腕部训练集中选 `1/3/5` 个完整试次作为有标签样本；
- 其余腕部训练窗口保留但标签改为 `-1`；
- 这些有标签试次不能再进入验证或测试；
- 可以用独立腕部验证集选模型，但要把验证标签成本写进论文。

## 论文实验矩阵

至少比较以下方法，并保证骨干网络、训练轮数和数据增强尽量一致：

| 编号 | 方法 | 作用 |
|---|---|---|
| B1 | 腕部数据从头训练 | 目标域下限 |
| B2 | 前臂训练后直接测试腕部 | 衡量原始域差异 |
| B3 | 前臂预训练 + 腕部微调 | 标准迁移基线 |
| B4 | DANN | 无条件对抗对齐 |
| B5 | Deep CORAL | 统计量对齐 |
| P | CS-TransNet 全模型 | 所提方法 |

标签预算建议使用 `0/1/3/5` 个试次每类。消融实验依次移除：

1. 电极坐标编码；
2. Channel-Set Transformer，改为通道平均；
3. CDAN；
4. CORAL；
5. 一致性伪标签；
6. 类原型约束。

主指标用 macro-F1 和 balanced accuracy，accuracy 作为辅助指标。每个设置至少
运行 5 个随机种子，报告均值、标准差和 95% 置信区间。多方法在相同受试者上的
结果用配对统计检验。另报告参数量、单窗口推理延迟和伪标签覆盖率。

## 最重要的实验边界

1. 训练、验证和测试必须按受试者/采集日/完整试次分组。相邻重叠窗口不能跨集合。
2. 前臂和腕部标签含义必须完全一致。名称相同但动作流程不同也会产生负迁移。
3. 如果前臂来自公开数据、腕部来自自采数据，设备、采样率、受试人群和动作协议
   都是混杂因素。论文结论应写成“跨数据集、跨部位迁移”，不能只归因于部位。
4. 最有说服力的采集方案是同一批受试者、相同动作、前臂与腕部同步采集，并增加
   跨日重贴电极测试。

## 代码位置

- `wrist_transfer/model.py`：多尺度编码器、Channel-Set Transformer、CDAN。
- `wrist_transfer/losses.py`：CORAL、信息最大化、EMA 类原型。
- `wrist_transfer/data.py`：NPZ 数据接口和 sEMG 增强。
- `wrist_transfer/train.py`：训练、早停、评估和模型保存。
- `scripts/make_synthetic.py`：8 通道前臂到 4 通道腕部的合成冒烟数据。

## 方法依据

- Ganin et al., *Domain-Adversarial Training of Neural Networks*, JMLR 2016.
- Long et al., *Conditional Adversarial Domain Adaptation*, NeurIPS 2018.
- Sun et al., *Return of Frustratingly Easy Domain Adaptation*, AAAI 2016.
- Laamerad et al., *Masked Autoencoder with Swin Transformer Network for
  Mitigating Electrode Shift in HD-EMG-based Gesture Recognition*, 2024.
- Soroushmojdehi et al., *Transfer learning in hand movement intention detection
  based on surface electromyography signals*, Frontiers in Neuroscience 2022.
