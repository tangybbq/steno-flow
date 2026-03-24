#!/usr/bin/env python3
"""
Run the trained model on a few sequences and print the results as token numbers.

Usage:
    ./infer.py                          # reads from corpus-001.txt
    ./infer.py --input corpus-001.txt   # explicit input file
    ./infer.py --count 5                # how many sequences to test

For each sequence, the input region (BOST through EOST inclusive) is fed to
the model, which then autoregressively generates tokens until it emits BOST
(the end-of-translation signal) or hits the generation length limit.

TODO: once a Rust `decode-tokens` command is available, pipe output through it
to display human-readable text rather than raw token numbers.
"""

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Constants (must match train.py) ---
BOST       = 281
EOST       = 282
IGNORE_IDX = -1
MAX_GEN    = 128

# --- Mamba backend (same fallback logic as train.py) ---
try:
    from mamba_ssm import Mamba as MambaLayer
except ImportError:
    from mamba_minimal import MambaBlock, ModelArgs

    class MambaLayer(nn.Module):
        def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
            super().__init__()
            args = ModelArgs(
                d_model=d_model, n_layer=1, vocab_size=1,
                d_state=d_state, d_conv=d_conv, expand=expand,
            )
            self.block = MambaBlock(args)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x)


class StenoModel(nn.Module):
    def __init__(self, num_tokens: int, d_word: int):
        super().__init__()
        self.embed   = nn.Embedding(num_tokens, d_word)
        self.mamba   = MambaLayer(d_model=d_word)
        self.unembed = nn.Linear(d_word, num_tokens, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        x = self.mamba(x)
        return self.unembed(x)


def load_sequences(path: str) -> list[list[int]]:
    seqs = []
    with open(path) as f:
        for line in f:
            toks = [int(t) for t in line.split() if t.isdigit()]
            if toks:
                seqs.append(toks)
    return seqs


def split_at_eost(seq: list[int]) -> tuple[list[int], list[int]]:
    """Split sequence into input (up to and including EOST) and expected output."""
    for i, t in enumerate(seq):
        if t == EOST:
            return seq[: i + 1], seq[i + 1 :]
    return seq, []


@torch.inference_mode()
def generate(model: StenoModel, input_tokens: list[int], device: torch.device) -> list[int]:
    """Autoregressively generate output tokens after EOST until BOST or MAX_GEN."""
    context = list(input_tokens)
    output  = []
    for _ in range(MAX_GEN):
        x      = torch.tensor([context], dtype=torch.long, device=device)
        logits = model(x)                          # (1, L, num_tokens)
        next_t = logits[0, -1, :].argmax().item()
        output.append(next_t)
        context.append(next_t)
        if next_t == BOST:
            break
    return output


def main():
    parser = argparse.ArgumentParser(description="Steno model inference")
    parser.add_argument("--input",      default="corpus-001.txt")
    parser.add_argument("--checkpoint", default="model.pt")
    parser.add_argument("--count",      type=int, default=5)
    args = parser.parse_args()

    device = (
        torch.device("cuda") if torch.cuda.is_available() else
        torch.device("mps")  if torch.backends.mps.is_available() else
        torch.device("cpu")
    )

    ckpt   = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = ckpt["config"]
    model  = StenoModel(config["num_tokens"], config["d_word"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded checkpoint ({config})\n")

    seqs = load_sequences(args.input)
    for i, seq in enumerate(seqs[: args.count]):
        inp, expected = split_at_eost(seq)
        predicted     = generate(model, inp, device)

        print(f"--- sequence {i + 1} ---")
        print(f"  input:     {inp}")
        print(f"  expected:  {expected}")
        print(f"  predicted: {predicted}")
        print()


if __name__ == "__main__":
    main()
