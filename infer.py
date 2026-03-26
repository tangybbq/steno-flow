#!/usr/bin/env python3
"""
Run the trained model on a few sequences and print the results as token numbers.

Usage:
    ./infer.py                          # reads from corpus-001.txt
    ./infer.py --input corpus-001.txt   # explicit input file
    ./infer.py --count 5                # how many sequences to test

For each sequence, the input/output regions alternate: steno strokes (up to
EOST) feed the model, which then autoregressively generates output tokens until
it emits BOST (the end-of-translation signal) or hits MAX_GEN.  After each
turn the ground-truth output is added to the context (teacher forcing) so that
subsequent turns see the full history.  If a turn fails to reach BOST within
MAX_GEN steps, inference stops for that sequence.

TODO: once a Rust `decode-tokens` command is available, pipe output through it
to display human-readable text rather than raw token numbers.
"""

import argparse
import subprocess
import shlex
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Constants (must match train.py) ---
BOST       = 281
EOST       = 282
IGNORE_IDX = -1
MAX_GEN    = 128

# --- RMSNorm (must match train.py) ---
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


# --- Mamba backend (same fallback logic as train.py) ---
try:
    from mamba_ssm import Mamba as _MambaCore

    class MambaLayer(nn.Module):
        def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
            super().__init__()
            self.norm  = RMSNorm(d_model)
            self.block = _MambaCore(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(self.norm(x)) + x

except ImportError:
    from mamba_minimal import ResidualBlock, ModelArgs

    class MambaLayer(nn.Module):
        def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
            super().__init__()
            args = ModelArgs(
                d_model=d_model, n_layer=1, vocab_size=1,
                d_state=d_state, d_conv=d_conv, expand=expand,
            )
            self.block = ResidualBlock(args)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x)


class StenoModel(nn.Module):
    def __init__(self, num_tokens: int, d_word: int, d_state: int = 16):
        super().__init__()
        self.embed   = nn.Embedding(num_tokens, d_word)
        self.mamba1  = MambaLayer(d_model=d_word, d_state=d_state)
        self.mamba2  = MambaLayer(d_model=d_word, d_state=d_state)
        self.mamba3  = MambaLayer(d_model=d_word, d_state=d_state)
        self.norm_f  = RMSNorm(d_word)
        self.unembed = nn.Linear(d_word, num_tokens, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        x = self.mamba1(x)
        x = self.mamba2(x)
        x = self.mamba3(x)
        x = self.norm_f(x)
        return self.unembed(x)


def load_sequences(path: str) -> list[list[int]]:
    seqs = []
    with open(path) as f:
        for line in f:
            toks = [int(t) for t in line.split() if t.isdigit()]
            if toks:
                seqs.append(toks)
    return seqs


def parse_turns(seq: list[int]) -> list[tuple[list[int], list[int]]]:
    """
    Split a sequence into (input_region, expected_output) pairs.

    Input region:  tokens from the current position up to and including EOST.
    Output region: tokens after EOST up to and including the next BOST.

    Each BOST that ends an output region also terminates that turn; the next
    turn's input begins immediately after.
    """
    turns = []
    i = 0
    n = len(seq)
    while i < n:
        # Input: up through EOST
        j = i
        while j < n and seq[j] != EOST:
            j += 1
        if j >= n:
            break
        inp = seq[i:j + 1]          # includes EOST

        # Output: after EOST through BOST
        k = j + 1
        while k < n and seq[k] != BOST:
            k += 1
        if k >= n:
            break
        out = seq[j + 1:k + 1]      # includes BOST

        turns.append((inp, out))
        i = k + 1                   # next turn starts after BOST
    return turns


@torch.inference_mode()
def generate(model: StenoModel, context: list[int], device: torch.device) -> list[int]:
    """Autoregressively generate output tokens until BOST or MAX_GEN."""
    ctx    = list(context)
    output = []
    for _ in range(MAX_GEN):
        x      = torch.tensor([ctx], dtype=torch.long, device=device)
        logits = model(x)                          # (1, L, num_tokens)
        next_t = logits[0, -1, :].argmax().item()
        output.append(next_t)
        ctx.append(next_t)
        if next_t == BOST:
            break
    return output


def find_decoder(bpe_path: str) -> list[str] | None:
    """Return a command list for steno-tok decode-tokens, or None if not found."""
    for candidate in ["./target/release/steno-tok", "./target/debug/steno-tok"]:
        import os
        if os.path.isfile(candidate):
            return [candidate, "decode-tokens", bpe_path]
    return None


def decode_display(tokens: list[int], decoder_cmd: list[str] | None) -> str:
    """Return a human-readable string for a token sequence.

    Uses the steno-tok decoder when available; falls back to raw numbers.
    """
    if decoder_cmd is None:
        return str(tokens)
    token_str = " ".join(str(t) for t in tokens)
    result = subprocess.run(decoder_cmd, input=token_str, capture_output=True, text=True)
    return result.stdout.rstrip("\n")


def main():
    parser = argparse.ArgumentParser(description="Steno model inference")
    parser.add_argument("--input",      default="corpus-001.txt")
    parser.add_argument("--checkpoint", default="model.pt")
    parser.add_argument("--bpe",        default="sflow.bpe")
    parser.add_argument("--count",      type=int, default=5)
    args = parser.parse_args()

    decoder_cmd = find_decoder(args.bpe)
    if decoder_cmd:
        print(f"Decoder: {shlex.join(decoder_cmd)}")
    else:
        print("Decoder: not found — printing raw token numbers")

    device = (
        torch.device("cuda") if torch.cuda.is_available() else
        torch.device("mps")  if torch.backends.mps.is_available() else
        torch.device("cpu")
    )

    ckpt   = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = ckpt["config"]
    model  = StenoModel(config["num_tokens"], config["d_word"], config.get("d_state", 16)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded checkpoint ({config})\n")

    def flush_same(same_run: list[int]) -> None:
        if not same_run:
            return
        if len(same_run) == 1:
            print(f"  turn {same_run[0]}: (same)")
        else:
            print(f"  turns {same_run[0]}-{same_run[-1]}: (same)")
        same_run.clear()

    seqs = load_sequences(args.input)
    for i, seq in enumerate(seqs[: args.count]):
        turns = parse_turns(seq)
        if not turns:
            continue

        print(f"--- sequence {i + 1} ({len(turns)} turn(s)) ---")
        context  = []
        same_run: list[int] = []
        for t_idx, (inp, expected) in enumerate(turns):
            turn_num = t_idx + 1
            context.extend(inp)
            predicted = generate(model, context, device)
            # Teacher-force the ground-truth output into the context.
            context.extend(expected)

            if predicted == expected:
                same_run.append(turn_num)
                continue

            # This turn differs — flush the accumulated same run, then show the diff.
            flush_same(same_run)
            print(f"  turn {turn_num}:")
            print(f"    input:     {decode_display(inp,       decoder_cmd)}")
            print(f"    expected:  {decode_display(expected,  decoder_cmd)}")
            print(f"    predicted: {decode_display(predicted, decoder_cmd)}")

            # If BOST wasn't reached the model is lost — stop this sequence.
            if not predicted or predicted[-1] != BOST:
                print(f"    (did not reach BOST within {MAX_GEN} steps, stopping)")
                break

        flush_same(same_run)
        print()


if __name__ == "__main__":
    main()
