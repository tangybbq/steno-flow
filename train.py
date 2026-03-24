#!/usr/bin/env python3
"""
Steno sequence model: Embedding → Mamba → Linear (lm_head)

Loss: next-token cross-entropy in bits/token, masked to the output region only.
Output region: tokens after EOST (282) through the next BOST (281) inclusive.
BOST is the end-of-translation signal for streaming inference.

Mamba backend selection (in priority order):
  1. mamba-ssm  — CUDA only, install with: pip install mamba-ssm
  2. mamba-minimal — CPU/MPS, copy mamba.py from
                     github.com/johnma2006/mamba-minimal as mamba_minimal.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# --- Configuration ---
d_word        = 64
num_tokens    = 558
BOST          = 281   # Beginning of stroke — end-of-output signal during inference
EOST          = 282   # End of stroke — start-of-output signal
IGNORE_IDX    = -1

learning_rate = 1e-3
num_epochs    = 10
batch_size    = 8
data_path     = "corpus-001.txt"

# --- Device selection ---
# Prefer CUDA (mamba-ssm), then MPS (mamba-minimal), then CPU
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")

# --- Mamba backend ---
try:
    from mamba_ssm import Mamba as MambaLayer
    _mamba_backend = "mamba-ssm (CUDA)"
except ImportError:
    try:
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

        _mamba_backend = "mamba-minimal (CPU/MPS)"
    except ImportError:
        raise ImportError(
            "No Mamba backend found.\n"
            "  CUDA: pip install mamba-ssm\n"
            "  CPU:  save mamba.py from github.com/johnma2006/mamba-minimal "
            "as mamba_minimal.py in this directory"
        )
print(f"Mamba backend: {_mamba_backend}")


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
            if t == BOST:
                in_output = False
        if t == EOST:
            in_output = True
    return mask


# --- Dataset ---
class StenoDataset(Dataset):
    def __init__(self, path: str):
        self.sequences: list[torch.Tensor] = []
        self.masks: list[torch.Tensor] = []
        with open(path) as f:
            for line in f:
                toks = [int(tok) for tok in line.split() if tok.isdigit()]
                if len(toks) < 2:
                    continue
                self.sequences.append(torch.tensor(toks, dtype=torch.long))
                self.masks.append(torch.tensor(output_mask_for(toks), dtype=torch.bool))

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        return self.sequences[idx], self.masks[idx]


def collate(batch):
    seqs, masks = zip(*batch)
    B       = len(seqs)
    max_len = max(s.size(0) for s in seqs)

    # Input tokens: all but the last position
    tokens_in = torch.zeros(B, max_len - 1, dtype=torch.long)
    # Targets: next token at each position; IGNORE_IDX where loss is masked
    targets   = torch.full((B, max_len - 1), IGNORE_IDX, dtype=torch.long)

    for i, (seq, mask) in enumerate(zip(seqs, masks)):
        L = seq.size(0)
        tokens_in[i, : L - 1] = seq[: L - 1]
        # Target at position j is seq[j+1]; include in loss only if mask[j+1] is True
        tgts = seq[1:].clone()
        tgts[~mask[1:]] = IGNORE_IDX
        targets[i, : L - 1] = tgts

    return tokens_in, targets


dataset = StenoDataset(data_path)
loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)

n_output = sum((m[1:]).sum().item() for _, m in dataset)
print(f"Loaded {len(dataset)} sequences, {n_output:,} output tokens")


# --- Model ---
class StenoModel(nn.Module):
    def __init__(self, num_tokens: int, d_word: int):
        super().__init__()
        self.embed   = nn.Embedding(num_tokens, d_word)
        self.mamba   = MambaLayer(d_model=d_word)
        self.unembed = nn.Linear(d_word, num_tokens, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, L) → logits: (B, L, num_tokens)
        x = self.embed(tokens)    # (B, L, d_word)
        x = self.mamba(x)         # (B, L, d_word)
        return self.unembed(x)    # (B, L, num_tokens)


model     = StenoModel(num_tokens, d_word).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
log2      = torch.log(torch.tensor(2.0, device=device))

print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")


checkpoint_path = "model.pt"


def save_checkpoint():
    torch.save({
        "model_state": model.state_dict(),
        "config": {"num_tokens": num_tokens, "d_word": d_word},
    }, checkpoint_path)


# --- Training loop ---
for epoch in range(num_epochs):
    total_loss   = 0.0
    total_tokens = 0

    for tokens_in, targets in loader:
        tokens_in = tokens_in.to(device)
        targets   = targets.to(device)

        logits = model(tokens_in)                       # (B, L, num_tokens)

        loss = F.cross_entropy(
            logits.reshape(-1, num_tokens),
            targets.reshape(-1),
            ignore_index=IGNORE_IDX,
        ) / log2

        n_active = (targets != IGNORE_IDX).sum().item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss   += loss.item() * n_active
        total_tokens += n_active

    avg = total_loss / total_tokens if total_tokens > 0 else float("nan")
    print(f"Epoch {epoch + 1:3d}/{num_epochs}: {avg:.4f} bits/tok  ({total_tokens:,} output tokens)")

save_checkpoint()
print(f"Saved checkpoint to {checkpoint_path}")
