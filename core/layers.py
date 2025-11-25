import torch
import torch.nn as nn
from core.attention import FockModeAttention, FastFockModeAttention

class FMAEncoderBlock(nn.Module):
    def __init__(self, d_model: int, num_modes: int, d_inner: int = None, d_ff: int = None, 
                 dropout: float = 0.1, use_fast: bool = True):
        super().__init__()
        if d_inner is None:
            d_inner = d_model
        if d_ff is None:
            d_ff = 4 * d_model

        # Use optimized FastFockModeAttention by default
        AttentionClass = FastFockModeAttention if use_fast else FockModeAttention
        self.attn = AttentionClass(d_model, d_inner, num_modes)
        self.ln1 = nn.LayerNorm(d_model)

        # Standard FFN
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, N, d_model)
        # FMA sublayer + residual
        attn_out = self.attn(x)
        x = x + self.dropout(attn_out)
        x = self.ln1(x)

        # FFN sublayer + residual
        ff_out = self.ff(x)
        x = x + self.dropout(ff_out)
        x = self.ln2(x)
        return x
