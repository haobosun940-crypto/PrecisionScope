# PrecisionScope 低精度训练分析工具

[English](README.md) · [实验口径](docs/protocol.md) · [逐层结果](examples/sample/summary.csv) · [下载首版](https://github.com/haobosun940-crypto/PrecisionScope/releases/tag/v0.1.0)

训练时把某一层的输入换成低精度，损失值可能几乎不变，梯度却已经偏移。PrecisionScope 在相同权重和同一批样本上重做前向和反向计算，比较 BF16、FP8 E4M3FN 和 FP8 E5M2 三种格式。你可以逐层定位影响最大的舍入位置，也能检查几个位置一起舍入的结果。

![输入层在 8 个检查点上的相对梯度变化](docs/stem.svg)

## 先看一个实验

内置的混合专家模型有 4 个专家，每个样本只进入其中 2 个。用固定的 64 个合成样本，观察 7 次 FP32 更新前后的 8 组权重。每次只改变一个位置的输入精度，与没有插入舍入操作的 FP32 对照组比较。

| 输入位置 | BF16 | E4M3FN | E5M2 |
|---|---:|---:|---:|
| 第一层 stem | 0.071% | 1.530% | 4.875% |
| 路由层 gate | 0.018% | 1.291% | 4.225% |
| 输出层 head | 0.036% | 0.647% | 1.340% |

表中是各检查点全模型梯度相对变化的均值，随机种子为 17。第一层使用 E5M2 时，损失的平均绝对变化只有 0.00111，梯度变化仍值得检查。换模型、换批次或换种子后，层的排序可能改变。示例使用合成数据，测量的是激活舍入的即时影响，不能据此判断真实硬件提速或最终模型质量。

## 在 Mac 上运行

1. 打开 [macOS 版](https://github.com/haobosun940-crypto/PrecisionScope/releases/download/v0.1.0/PrecisionScope-0.1.0-macOS.zip)，或按[构建说明](macos/README.md)从源码编译。支持 macOS 14 及以上的 Apple 芯片和 Intel Mac。分发版使用本地签名，未经过苹果公证。
2. 选中左侧的格式和层，拖动检查点滑块。先看同一步三种格式的差异，再看下方哪一个参数对梯度差平方和贡献最大。输入被舍入的位置与梯度变化最大的参数可能分属不同层。
3. 点击「运行实验」，选择模型、激活对照、缩放方式和检查点数。读取报告无需 Python，运行实验需要安装 PyTorch 的 Python 解释器。程序会在你选定的位置新建子目录。
4. 其他系统可以直接下载[离线交互报告](https://github.com/haobosun940-crypto/PrecisionScope/releases/download/v0.1.0/PrecisionScope-sample.html)，或使用下方的命令行工具。

## 从源码开始

```sh
git clone https://github.com/haobosun940-crypto/PrecisionScope.git
cd PrecisionScope
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
precisionscope demo --out runs/first
```

打开 `runs/first/report.html` 查看曲线。原生应用读取同目录下的 `report.json`。`measurements.csv` 保存逐步结果，`summary.csv` 保存按干预位置与格式分组的汇总。重新运行时换个目录可以保留上一轮结果。

```sh
# 只比较两个 FP8 格式和同位置 BF16 对照，每行独立缩放
precisionscope demo --reference bf16 --scaling row --out runs/paired

# 同时舍入第一层和路由层的输入
precisionscope demo --scope joint --targets stem gate --out runs/joint

# 用 17、42、123 三个种子重复测量，以 BF16 为对照
python examples/repeat_seeds.py
```

三个种子会改变初始化和合成样本。重新测量后，第一层 E4M3FN 相对 BF16 的梯度变化均值分别为 1.54%、5.76%、2.35%。[逐种子表](examples/across_seeds.csv)保留了各次结果和样本标准差。比较前要先看对照组，不能把这组数直接当成上表的重复。

## 接入自己的模型

参见 [PyTorch 示例](README.md#probe-your-own-pytorch-model)和[不下载权重的微型 Llama 示例](examples/transformer_local.py)。模型参数和浮点缓冲区使用 FP32，输入测量位置可以指定。每次测量会复制模型并对参数求梯度，先从小模型和少数层开始。当前已在 CPU 验证，未测试 CUDA 和分布式训练。

本项目采用 [MIT 许可](LICENSE)。欢迎用能复现问题的小模型和合成数据[提交反馈](https://github.com/haobosun940-crypto/PrecisionScope/issues)。
