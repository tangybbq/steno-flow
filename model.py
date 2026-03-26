"""
Shared model definition: RMSNorm, MambaLayer (with backend fallback), StenoModel.
Imported by both train.py and infer.py.
"""

import torch
import torch.nn as nn


# --- RMSNorm ---
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps    = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


# --- Mamba backend ---
try:
    from mamba_ssm import Mamba as _MambaCore

    class MambaLayer(nn.Module):
        """mamba-ssm block with pre-norm and residual connection."""
        def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
            super().__init__()
            self.norm  = RMSNorm(d_model)
            self.block = _MambaCore(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(self.norm(x)) + x

    mamba_backend = "mamba-ssm (CUDA)"
except ImportError:
    try:
        from mamba_minimal import ResidualBlock, ModelArgs

        class MambaLayer(nn.Module):
            """mamba-minimal block (ResidualBlock already includes norm + residual)."""
            def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
                super().__init__()
                args = ModelArgs(
                    d_model=d_model, n_layer=1, vocab_size=1,
                    d_state=d_state, d_conv=d_conv, expand=expand,
                )
                self.block = ResidualBlock(args)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.block(x)

        mamba_backend = "mamba-minimal (CPU/MPS)"
    except ImportError:
        raise ImportError(
            "No Mamba backend found.\n"
            "  CUDA: pip install mamba-ssm\n"
            "  CPU:  save mamba.py from github.com/johnma2006/mamba-minimal "
            "as mamba_minimal.py in this directory"
        )


# --- Model ---
class StenoModel(nn.Module):
    def __init__(self, num_tokens: int, d_word: int, d_state: int = 16, num_layers: int = 3):
        super().__init__()
        self.embed   = nn.Embedding(num_tokens, d_word)
        self.layers  = nn.ModuleList(
            [MambaLayer(d_model=d_word, d_state=d_state) for _ in range(num_layers)]
        )
        self.norm_f  = RMSNorm(d_word)
        self.unembed = nn.Linear(d_word, num_tokens, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        for layer in self.layers:
            x = layer(x)
        x = self.norm_f(x)
        return self.unembed(x)
