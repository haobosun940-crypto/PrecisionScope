"""Probe a randomly initialized miniature Llama on synthetic tokens.

Install PrecisionScope and `pip install 'transformers>=4.48,<6'`, then run
`python examples/transformer_local.py --out runs/tiny-llama`. Everything from
model construction through report export runs locally without fetching weights.
"""

import argparse
import os
from pathlib import Path

import torch

from precisionscope import probe, save_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/tiny-llama"))
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    import transformers
    from transformers import LlamaConfig, LlamaForCausalLM

    seed = 17
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        use_cache=False,
    )
    model = LlamaForCausalLM(config).float().eval()
    tokens = torch.randint(config.vocab_size, (2, 16), generator=torch.Generator().manual_seed(18))

    def loss_fn(net):
        # LlamaForCausalLM shifts labels internally for next-token prediction.
        return net(input_ids=tokens, labels=tokens).loss

    targets = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.down_proj",
    ]
    rows = probe(model, loss_fn, targets=targets, seed=seed)
    path = save_report(
        rows,
        args.out,
        meta={
            "model": "Tiny Llama (random initialization)",
            "source": "Two sequences of 16 synthetic tokens",
            "seed": seed,
            "steps": 1,
            "scope": "single",
            "scaling": "tensor",
            "reference": "fp32",
            "device": "cpu",
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
        },
    )
    print(f"{len(rows)} measurements saved to {path}")


if __name__ == "__main__":
    main()
