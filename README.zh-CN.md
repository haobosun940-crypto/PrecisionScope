# PrecisionScope 低精度训练分析工具

[English](README.md) · [下载 v0.2.0](https://github.com/haobosun940-crypto/PrecisionScope/releases/tag/v0.2.0) · [实验方法](docs/protocol.md) · [完整复现步骤](docs/experiments.md)

PrecisionScope 在同一组权重、同一批样本上，比较低精度舍入前后的损失和梯度。训练期间可以定期采样。你能看到在哪一层舍入影响最大、梯度差集中在哪些模块，以及稀疏专家模型里有多少次路由发生了变化。

## 先看两个实测案例

**在混合专家模型里，少数路由切换也可能伴随明显的梯度变化。** 打开[四层 MoE 报告](https://github.com/haobosun940-crypto/PrecisionScope/releases/download/v0.2.0/PrecisionScope-MoE.html)，选中 `blocks.0.gate`、E4M3FN 和第 12 步。64 个合成样本经过 4 个路由层，共有 256 次选择专家的机会。只有 2 次选出的专家集合变化，但全模型梯度相对差达到 35.83%。这个数字描述两次计算的差异，无法单独证明路由切换造成了全部偏差。

**在预训练语言模型里，单个位置可以改变两种格式的误差排序。** 打开 [SmolLM2-135M 报告](https://github.com/haobosun940-crypto/PrecisionScope/releases/download/v0.2.0/PrecisionScope-SmolLM2.html)。训练前，在一段 28 个词元的短文上，只舍入第 29 层前馈网络输出投影的输入。以下结果均以相同位置的 BF16 激活为对照，梯度只统计第 0、14、29 层的三个投影权重矩阵。

| 处理方式 | E4M3FN 梯度相对差 | E5M2 梯度相对差 |
|---|---:|---:|
| 所有位置都用对应的 FP8 格式 | 25.95% | 10.46% |
| 首个位置保留 BF16，其余位置使用 FP8 | 1.14% | 2.13% |

第二行来自[单独的消融实验](examples/position_ablation.py)。改变一个位置后，误差较小的格式也变了。这个结果只适用于当前文本、权重和舍入点，尚不足以制定通用的混合精度策略。

## 在 Mac 上查看和运行

1. 下载 [Mac 原生应用](https://github.com/haobosun940-crypto/PrecisionScope/releases/download/v0.2.0/PrecisionScope-0.2.0-macOS.zip)，或[从源码构建](macos/README.md)。支持 macOS 14 以上的 Apple 芯片与 Intel Mac，分发版采用本地签名，未经过苹果公证。
2. 「内置示例」可切换两个实验。左侧选舍入位置和格式，右侧在「模块追踪」与曲线之间切换。热力图中的列代表检查点，行代表梯度发生变化的模块。点击单元格能查看对应步骤的结果。
3. 梯度相对差增大时，同时查看「梯度差范数」和「对照梯度范数」。如果分母下降更快，绝对差减小也会出现相对差增大。热力图只保留贡献最大的若干项，未列出的模块不能按零处理。
4. 点击「运行实验」可运行合成分类任务，选择采样间隔、随机种子和梯度统计范围。查看内置报告无需 Python。运行实验或恢复报告需要本地 Python 和 PyTorch。预训练模型实验使用下面的独立脚本。

## 安装 Python 包

```sh
git clone https://github.com/haobosun940-crypto/PrecisionScope.git
cd PrecisionScope
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
precisionscope demo --model moe-wide --steps 15 --every 2 --memory shared --out runs/wide
```

需要 Python 3.10+ 和支持 CPU float8 转换的 PyTorch 2.4+。上述命令从第 0 步开始，每隔两次更新测量一次，直到第 14 步，产生 8 个检查点。示例有 211.75 万个参数，默认只逐个测量 6 处输入。打开 `runs/wide/report.html` 查看离线报告，原生应用读取 `report.json`。逐步数据保存在 `measurements.csv`，分组统计保存在 `summary.csv`。

训练中断后，在应用选择「恢复报告」并打开对应的 `trace` 文件夹，或运行以下命令。

```sh
precisionscope recover runs/wide/trace --out runs/recovered
```

每个已完成的采样点单独保存。要继续训练，需要先由自己的训练程序恢复权重、优化器、随机状态和数据位置。用相同配置创建 `TrainingTrace(..., resume=True)`，再从已记录的最后一步之后继续测量。

## 接入自己的研究

- [训练循环示例](README.md#add-measurements-to-a-training-loop)展示如何固定测量批次并按步采样。默认每次复制模型，`shared` 只适合可信、不会原地改写权重的模型。
- [SmolLM2 复现实验](docs/experiments.md)需要自行取得公开权重。仓库和应用不包含预训练权重。
- [离线微型 Llama](examples/transformer_local.py)使用随机初始化和合成词元。[跨种子示例](examples/repeat_seeds.py)可查看不同初始化和合成样本带来的波动。

本版本已在 CPU 验证，采用 FP32 计算和指定位置的低精度激活舍入。尚未验证 CUDA、分布式训练或原生 FP8 性能。项目采用 [MIT 许可](LICENSE)，欢迎用合成输入[提交可复现的问题](https://github.com/haobosun940-crypto/PrecisionScope/issues)。
