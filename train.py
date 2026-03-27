#!/usr/bin/env python3
"""
Steno sequence model: Embedding → Mamba × N → RMSNorm → Linear (lm_head)

Loss: next-token cross-entropy in bits/token, masked to the output region only.
Output region: tokens after EOST (282) through the next BOST (281) inclusive.
BOST is the end-of-translation signal for streaming inference.

Training data is generated fresh at the start of each epoch by calling
`steno-tok train`, which randomly samples from the exercise corpus.  This
gives varied data across epochs and avoids overfitting to a fixed sequence
ordering.

Mamba backend selection (in priority order):
  1. mamba-ssm  — CUDA only, install with: pip install mamba-ssm
  2. mamba-minimal — CPU/MPS, copy mamba.py from
                     github.com/johnma2006/mamba-minimal as mamba_minimal.py
"""

import os
import subprocess
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import config
from model import StenoModel, mamba_backend


# --- Training configuration ---
exercises_dir = os.path.join(os.path.dirname(__file__), "phoenix/exercises")


# --- Vocabulary size: derived from the BPE file ---
def count_bpe_merges(path: str) -> int:
    """Count merge rules in a BPE file to determine the vocabulary size."""
    count = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                count += 1
    return count


num_tokens = config.TOK_BPE_BASE + count_bpe_merges(config.bpe_path)


# --- Device selection ---
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")
print(f"Mamba backend: {mamba_backend}")


# --- steno-tok binary ---
def find_steno_tok() -> str:
    for path in ["./target/release/steno-tok", "./target/debug/steno-tok"]:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "steno-tok binary not found; build it with: cargo build --release"
    )


steno_tok = find_steno_tok()
print(f"Using steno-tok: {steno_tok}")
print(f"Vocabulary: {num_tokens} tokens ({count_bpe_merges(config.bpe_path)} BPE merges)")


# --- Data generation ---
def generate_epoch_data(verbose: bool = False) -> list[list[int]]:
    """Call steno-tok train to produce a fresh set of training sequences."""
    cmd = [
        steno_tok, "train", exercises_dir, config.bpe_path,
        "--dict", config.dict_path,
        "--context", str(config.context_len),
        "--count", str(config.sequences_per_epoch),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    if verbose and result.stderr:
        for line in result.stderr.splitlines():
            print(f"  [steno-tok] {line}")
    sequences = []
    for line in result.stdout.splitlines():
        toks = [int(t) for t in line.split() if t.isdigit()]
        if len(toks) >= 2:
            sequences.append(toks)
    return sequences


# --- Loss mask ---
def output_mask_for(tokens: list[int]) -> list[bool]:
    """
    Returns a bool list, True at positions in the output region.
    Output region: tokens after EOST up to and including the next BOST.
    """
    mask = [False] * len(tokens)
    in_output = False
    for i, t in enumerate(tokens):
        if in_output:
            mask[i] = True
            if t == config.BOST:
                in_output = False
        if t == config.EOST:
            in_output = True
    return mask


# --- Dataset ---
class StenoDataset(Dataset):
    def __init__(self, sequences: list[list[int]]):
        self.sequences = [torch.tensor(s, dtype=torch.long) for s in sequences]
        self.masks     = [torch.tensor(output_mask_for(s), dtype=torch.bool) for s in sequences]

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        return self.sequences[idx], self.masks[idx]


def collate(batch):
    seqs, masks = zip(*batch)
    B       = len(seqs)
    max_len = max(s.size(0) for s in seqs)

    tokens_in = torch.zeros(B, max_len - 1, dtype=torch.long)
    targets   = torch.full((B, max_len - 1), config.IGNORE_IDX, dtype=torch.long)

    for i, (seq, mask) in enumerate(zip(seqs, masks)):
        L = seq.size(0)
        tokens_in[i, : L - 1] = seq[: L - 1]
        tgts = seq[1:].clone()
        tgts[~mask[1:]] = config.IGNORE_IDX
        targets[i, : L - 1] = tgts

    return tokens_in, targets


model     = StenoModel(num_tokens, config.d_word, config.d_state, config.num_layers).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
log2      = torch.log(torch.tensor(2.0, device=device))
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")


def save_checkpoint():
    torch.save({
        "model_state": model.state_dict(),
        "config": {
            "num_tokens": num_tokens,
            "d_word":     config.d_word,
            "d_state":    config.d_state,
            "num_layers": config.num_layers,
        },
    }, config.checkpoint_path)


# --- Training loop ---
for epoch in range(config.num_epochs):
    # Generate a fresh dataset for this epoch.  Print steno-tok's stderr only
    # on the first epoch (it reports corpus stats that don't change).
    seqs    = generate_epoch_data(verbose=(epoch == 0))
    dataset = StenoDataset(seqs)
    loader  = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, collate_fn=collate)

    n_output = sum((m[1:]).sum().item() for _, m in dataset)
    print(
        f"Epoch {epoch + 1:3d}/{config.num_epochs}: "
        f"{len(dataset):,} sequences, {n_output:,} output tokens",
        end="", flush=True,
    )

    total_loss   = 0.0
    total_tokens = 0

    for tokens_in, targets in loader:
        tokens_in = tokens_in.to(device)
        targets   = targets.to(device)

        logits = model(tokens_in)                       # (B, L, num_tokens)

        loss = F.cross_entropy(
            logits.reshape(-1, num_tokens),
            targets.reshape(-1),
            ignore_index=config.IGNORE_IDX,
        ) / log2

        n_active = (targets != config.IGNORE_IDX).sum().item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss   += loss.item() * n_active
        total_tokens += n_active

    avg = total_loss / total_tokens if total_tokens > 0 else float("nan")
    print(f" → {avg:.4f} bits/tok")

save_checkpoint()
print(f"Saved checkpoint to {config.checkpoint_path}")
