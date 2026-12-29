"""Probe local SmolLM2-135M weights before and during a short partial fine-tune."""

import argparse
import os
from pathlib import Path

import torch

from precisionscope import TrainingTrace

# Short, separate texts written for this integration test.
PROBE_TEXT = (
    "In May the river rose above the bridge. A week later the water was low enough "
    "to reveal a row of stones under the eastern arch."
)
TRAIN_TEXTS = (
    "By noon the ferry had reached the opposite bank. The crew secured the ropes.",
    "A line of wet leaves on the wall marked the highest point of the flood.",
    "The surveyors measured the stream at dawn and entered each reading in a log.",
    "Two walkers stopped near the canal and watched a narrow boat pass the lock.",
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path, help="local safetensors model and tokenizer directory")
    p.add_argument("--out", type=Path, default=Path("runs/smollm2"))
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    import transformers
    from tokenizers import Tokenizer
    from transformers import LlamaForCausalLM

    torch.set_num_threads(2)
    torch.manual_seed(17)
    tokenizer = Tokenizer.from_file(str(args.weights / "tokenizer.json"))
    net = (
        LlamaForCausalLM.from_pretrained(
            args.weights,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="eager",
        )
        .float()
        .eval()
    )
    net.config.use_cache = False
    layers = net.config.num_hidden_layers
    if layers != 30 or net.config.hidden_size != 576:
        p.error("expected the 30-layer, 576-wide SmolLM2-135M architecture")
    sites = [f"model.layers.{i}.mlp.down_proj" for i in (0, 14, 29)]
    names = sorted(f"{name}.weight" for name in sites)
    for name, param in net.named_parameters():
        param.requires_grad_(name in names)
    trainable = [p for p in net.parameters() if p.requires_grad]
    if len(trainable) != 3:
        raise ValueError("could not locate the three down projections")

    def tokens(text):
        return torch.tensor([tokenizer.encode(text).ids], dtype=torch.long)

    batch = tokens(PROBE_TEXT)

    def loss(model):
        return model(input_ids=batch, labels=batch, use_cache=False).loss

    trace = TrainingTrace(
        args.out / "trace",
        loss,
        model_name="SmolLM2-135M",
        batch_id="river-v1",
        every=2,
        targets=sites,
        reference="bf16",
        seed=17,
        memory="shared",
        grad_targets=names,
        scaling="row",
        metadata={
            "source": "Pretrained language model · fixed short text",
            "device": "cpu",
            "parameters": sum(p.numel() for p in net.parameters()),
            "trainable_parameters": sum(p.numel() for p in trainable),
            "probe_tokens": batch.shape[-1],
            "planned_updates": len(TRAIN_TEXTS),
            "optimizer": "SGD",
            "learning_rate": 0.0001,
            "transformers": transformers.__version__,
        },
    )
    # Eval mode keeps dropout disabled. Autograd still updates the three projections.
    optimizer = torch.optim.SGD(trainable, lr=0.0001)
    trace.record(net, 0)
    for step, text in enumerate(TRAIN_TEXTS, start=1):
        optimizer.zero_grad(set_to_none=True)
        ids = tokens(text)
        net(input_ids=ids, labels=ids, use_cache=False).loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        trace.record(net, step)
    print(trace.export(args.out))


if __name__ == "__main__":
    main()
