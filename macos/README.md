# PrecisionScope for macOS

The Chinese-language SwiftUI viewer compares layer interventions across formats and checkpoints. It reads local JSON directly. Opening a report does not start Python, contact a server or execute model code.

## Build and open

Use macOS 14 or newer with a compatible Apple Swift toolchain and macOS SDK. From the repository root, run

```sh
./macos/check.sh
./macos/build.sh
open macos/dist/PrecisionScope.app
```

The build creates an ad hoc signed universal application for Apple silicon and Intel, replacing the copy under `macos/dist`. It bundles both experiment reports and the Python package source. Rebuild after updating those files. No Python runtime or PyTorch is bundled.

## Trace a change in the gradient

1. Open a schema v1 `report.json` with **打开报告** (⌘O). The app starts with the synthetic wide MoE trace. Choose **内置示例** to switch to the pretrained SmolLM2 trace. No model weights are bundled. Older reports without module shares open on the original curves.
2. Choose a format, a metric and an intervention in the left pane. Bars compare the arithmetic means over valid observations within that format. Their scale follows the largest visible mean.
3. **模块追踪** tracks the share of the squared gradient difference attributable to each parameter-owning module, within the reported gradient scope. A restricted scope can be expanded to see the parameter names. Rows stay in descending order of their highest recorded share. Click a cell to compare its checkpoint with the previous sampled one. The leading module can change even if the overall error shrinks.
4. A dot marks a module omitted from that step’s top K. A dash means the observation is missing. A question mark means the observation lacks a module breakdown. Zero denotes no gradient difference. Fractions in a truncated column may add up to less than 100%.
5. **指标曲线** compares the formats over time. Missing or undefined observations break the line. The table follows the checkpoint slider. Expand the routing summary to inspect top-two expert set changes per gate. Its denominator counts sample and routing-layer pairs.
6. **导出 CSV** (⌘E) exports every measurement. Undefined ratios become empty cells. Module and routing dictionaries are encoded as JSON cells.

## Run or recover a CPU experiment

Choose **运行实验** to run the synthetic classification task. Select a trusted local Python 3.10+ executable with PyTorch 2.4+ installed, including a virtual environment executable. Alternatively set `PRECISIONSCOPE_PYTHON` before launching the app executable. A saved selection takes precedence.

Choose the network, activation reference, FP8 scaling, intervention scope, memory mode, gradient scope, maximum retained modules and random seed. The wide model evaluates representative sites across four sparse blocks. The candidate count includes step 0 and the final step. For example, eight candidates at interval three produce observations at 0, 3, 6 and 7.

Each run writes a new folder inside the selected destination, including JSON, HTML, CSV and a trace directory. **停止** ends the process and keeps saved records. **恢复报告** runs the bundled recovery command on a trace directory containing `manifest.json` and completed observations. It exports a fresh report without continuing training. For custom models, use the Python API and open the resulting JSON here.
