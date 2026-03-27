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
import os
import subprocess
import shlex
import torch

import config
from model import StenoModel

MAX_GEN = 128
CONF_THRESHOLD = 0.8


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
        while j < n and seq[j] != config.EOST:
            j += 1
        if j >= n:
            break
        inp = seq[i:j + 1]          # includes EOST

        # Output: after EOST through BOST
        k = j + 1
        while k < n and seq[k] != config.BOST:
            k += 1
        if k >= n:
            break
        out = seq[j + 1:k + 1]      # includes BOST

        turns.append((inp, out))
        i = k + 1                   # next turn starts after BOST
    return turns


@torch.inference_mode()
def generate(
    model: StenoModel, context: list[int], device: torch.device
) -> tuple[list[int], list[float]]:
    """Autoregressively generate output tokens until BOST or MAX_GEN.

    Returns (tokens, confidences) where confidences[i] is the softmax
    probability of the selected (argmax) token at step i.
    """
    ctx         = list(context)
    output      = []
    confidences = []
    for _ in range(MAX_GEN):
        x           = torch.tensor([ctx], dtype=torch.long, device=device)
        logits      = model(x)                          # (1, L, num_tokens)
        probs       = torch.softmax(logits[0, -1, :], dim=-1)
        next_t      = probs.argmax().item()
        output.append(next_t)
        confidences.append(probs[next_t].item())
        ctx.append(next_t)
        if next_t == config.BOST:
            break
    return output, confidences


def find_decoder(bpe_path: str) -> list[str] | None:
    """Return a command list for steno-tok decode-tokens, or None if not found."""
    for candidate in ["./target/release/steno-tok", "./target/debug/steno-tok"]:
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
    parser.add_argument("--checkpoint", default=config.checkpoint_path)
    parser.add_argument("--bpe",        default=config.bpe_path)
    parser.add_argument("--count",      type=int, default=5)
    parser.add_argument("--threshold",  type=float, default=CONF_THRESHOLD,
                        help="flag predictions whose min per-token confidence is below this")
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
    cfg    = ckpt["config"]
    model  = StenoModel(
        cfg["num_tokens"],
        cfg["d_word"],
        cfg.get("d_state", 16),
        cfg.get("num_layers", 3),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded checkpoint ({cfg})\n")

    threshold = args.threshold

    def conf_tag(confidences: list[float]) -> str:
        """Return a confidence annotation string for a generated sequence."""
        if not confidences:
            return ""
        min_conf = min(confidences)
        flag     = " !" if min_conf < threshold else ""
        return f" [conf: {min_conf:.2f}{flag}]"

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
            predicted, confidences = generate(model, context, device)
            # Teacher-force the ground-truth output into the context.
            context.extend(expected)

            min_conf = min(confidences) if confidences else 1.0
            low_conf = min_conf < threshold

            if predicted == expected:
                if low_conf:
                    # Correct but uncertain — worth calling out.
                    flush_same(same_run)
                    print(f"  turn {turn_num}: (same){conf_tag(confidences)}")
                else:
                    same_run.append(turn_num)
                continue

            # This turn differs — flush the accumulated same run, then show the diff.
            flush_same(same_run)
            print(f"  turn {turn_num}:")
            print(f"    input:     {decode_display(inp,       decoder_cmd)}")
            print(f"    expected:  {decode_display(expected,  decoder_cmd)}")
            print(f"    predicted: {decode_display(predicted, decoder_cmd)}{conf_tag(confidences)}")

            # If BOST wasn't reached the model is lost — stop this sequence.
            if not predicted or predicted[-1] != config.BOST:
                print(f"    (did not reach BOST within {MAX_GEN} steps, stopping)")
                break

        flush_same(same_run)
        print()


if __name__ == "__main__":
    main()
