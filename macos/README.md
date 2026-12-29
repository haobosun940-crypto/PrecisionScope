# PrecisionScope for macOS

The Chinese-language SwiftUI viewer compares layer interventions across formats and checkpoints. It reads local JSON directly. Opening a report does not start Python, contact a server or execute model code.

## Build and open

Use macOS 14 or newer with a compatible Apple Swift toolchain and macOS SDK. Run these commands from the repository root.

```sh
./macos/check.sh
./macos/build.sh
open macos/dist/PrecisionScope.app
```

The build creates an ad hoc signed universal application for Apple silicon and Intel. It includes the sample report and the Python package source, without a bundled Python runtime or PyTorch. Rebuild after updating the source or sample. The build replaces the copy under `macos/dist`.

## Inspect a run

- **打开报告** (⌘O) loads a v1 `report.json`. The app starts with the included synthetic MoE example.
- Choose an intervention format and metric in the left pane. Bars compare the per-target arithmetic means over valid checkpoints within that format. Their scale follows the largest visible mean.
- Select a target and drag the checkpoint slider to inspect all available formats at the same step. The chart breaks at absent or undefined observations. A dash denotes missing or undefined values.
- **导出 CSV** (⌘E) exports every measurement, including rows outside the current selection. Undefined ratios become empty cells.

## Optional local experiment

Choose **运行实验** to run the included CPU demonstration on synthetic data. It needs a trusted local Python 3.10+ environment with PyTorch 2.4+ installed. The dialog lets you select an interpreter, including a virtual environment executable. Alternatively set `PRECISIONSCOPE_PYTHON` before launching the executable. A saved selection takes priority.

Choose the network, reference, scaling, intervention scope and checkpoint count. The app creates a new subdirectory inside the selected destination, runs the bundled CLI and loads its report. The output folder also contains the CLI's HTML and CSV files. For custom model probes, use the Python API and open the resulting JSON here.
