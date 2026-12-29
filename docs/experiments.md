# Two experiments with PrecisionScope 0.2

These small runs exercise the measurement protocol. They do not estimate the average effect of FP8 across data sets, model families or training regimes.

## A routing count alone misses a change in gradient direction and size

```sh
precisionscope demo --model moe-wide --steps 15 --every 2 --memory shared --seed 17 --out runs/wide
```

The [saved report](../examples/trace/report.json) uses 64 fixed synthetic examples, four residual blocks, eight experts per block and two experts per example per block. FP32 AdamW updates use fresh batches of 64, learning rate 0.001 and weight decay 0.01. The six intervention sites are listed in the report. The probes compare one site at a time with FP32, using a separate FP8 scale per tensor. Each checkpoint follows the stated number of updates.

At step 12, rounding the input to the first router to E4M3FN changed loss from 0.098508 to 0.104883. Across the full trainable parameter set the gradient difference norm was 0.16019, compared with a reference norm of 0.44713. The ratio was 35.83%. The first router kept its original top-2 set. Routers in blocks 1 and 3 each changed one assignment out of 64. Counts alone cannot explain how gradients propagate.

The denominator also matters. When the stem was rounded to E5M2, the absolute gradient difference fell from 0.26744 to 0.09156 between steps 0 and 14. The reference norm fell faster, from 4.23673 to 0.48519. The relative change therefore rose from 6.31% to 18.87%. Check all three metrics before interpreting a trend.

## One position changed the ordering of the two FP8 formats

The second example uses [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) at revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. The safetensors file used here has SHA-256 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1`. The model files are separate from this repository.

Install the project as shown in the [README](../README.md). With the optional dependencies below, download the four public files once, then run the two examples offline.

```sh
python -m pip install 'transformers>=5,<6' tokenizers safetensors numpy ml_dtypes huggingface_hub
hf download HuggingFaceTB/SmolLM2-135M config.json tokenizer.json tokenizer_config.json model.safetensors \
    --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --local-dir runs/weights
python examples/pretrained_trace.py runs/weights --out runs/smollm2
python examples/position_ablation.py runs/weights --out runs/ablation
```

The [training example](../examples/pretrained_trace.py) loads the weights into FP32, disables the attention cache, leaves dropout off and enables gradients only for the down projection weights in blocks 0, 14 and 29. This selection covers 2,654,208 of 134,515,008 parameters. Four different short training texts drive four SGD updates at 0.0001. A fixed 28-token passage supplies the next-token probe loss. At steps 0, 2 and 4, each of the three projection inputs is rounded separately using one scale per token. Each FP8 intervention has a matched BF16 activation reference at the same site.

The [recorded trace](../examples/trace/smollm2.json) has 18 measurements. Before any update, at the final projection in block 29, E4M3FN changed loss by +0.00563 and E5M2 by +0.02305. The gradient vector across the three selected matrices showed the opposite ordering.

| Block 29 intervention at step 0 | E4M3FN relative gradient change | E5M2 relative gradient change |
|---|---:|---:|
| Round every position | 25.9513% | 10.4615% |
| Restore only the first position to BF16 | 1.1396% | 2.1285% |
| Restore only newly zeroed elements to BF16 | 25.9514% | No new zeros |

The [independent check](../examples/position_ablation.py) uses NumPy and ml_dtypes for rounding with a custom identity backward pass. It repeats the step-0 test without using the probe engine. Restoring the 36 newly zeroed elements alone made little difference. Restoring the first token’s entire input vector reversed the ordering on this passage. [Raw ablation results](../examples/trace/ablation.json) include the two interventions and projection of the first position’s contribution onto the weight-gradient difference. Those signed projection fractions and the heatmap’s nonnegative shares of squared norm describe different quantities.

Both experiments were run on an Apple silicon CPU with Python 3.14.0 and PyTorch 2.13.0. The language-model example used Transformers 5.27.1. Inputs, checkpoints and parameter selections differ between the experiments. Their scores should not be compared as a ranking of model architectures.
