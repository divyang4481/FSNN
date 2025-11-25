import torch
import torch.nn as nn
import torch.nn.functional as F

class FastFockModeAttention(nn.Module):
    """
    Optimized Fock-Mode Attention for GPU efficiency:
    - Uses einsum for fused matmuls
    - Conv1d for mode interaction (faster than Linear)
    - Tensor-core friendly dimensions
    - AMP-compatible
    """
    def __init__(self, d_model: int, d_inner: int, num_modes: int):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_inner
        self.num_modes = num_modes
        
        # Ensure tensor-core friendly dims
        assert d_model % 8 == 0, f"d_model={d_model} must be multiple of 8 for tensor cores"
        assert d_inner % 8 == 0, f"d_inner={d_inner} must be multiple of 8 for tensor cores"
        assert num_modes % 8 == 0, f"num_modes={num_modes} must be multiple of 8 for tensor cores"

        # token -> inner
        self.w_in = nn.Linear(d_model, d_inner)

        # emission / absorption projections
        self.w_g = nn.Linear(d_model, num_modes)
        self.w_h = nn.Linear(d_model, num_modes)

        # mode interaction: Conv1d instead of Linear for fusion
        self.mode_ln = nn.LayerNorm(d_inner)
        self.mode_conv1 = nn.Conv1d(d_inner, 4 * d_inner, kernel_size=1)
        self.mode_conv2 = nn.Conv1d(4 * d_inner, d_inner, kernel_size=1)
        self.gelu = nn.GELU()

        # inner -> output
        self.w_out = nn.Linear(d_inner, d_model)

    def forward(self, x):
        """
        x: (B, N, d_model)
        """
        B, N, D = x.shape
        
        # 1) Token -> inner space
        z = self.w_in(x)  # (B, N, d_inner)

        # 2) Emission / absorption coefficients
        g_logits = self.w_g(x)  # (B, N, M)
        h_logits = self.w_h(x)  # (B, N, M)
        g = F.softmax(g_logits, dim=-1)
        h = F.softmax(h_logits, dim=-1)

        # 3) Token -> mode: S = G^T Z (FUSED with einsum)
        S = torch.einsum("bnm,bnd->bmd", g, z)  # (B, M, d_inner)

        # 4) Mode interaction with Conv1d (faster than Linear)
        S_norm = self.mode_ln(S)  # (B, M, d_inner)
        
        # Transpose for Conv1d: (B, M, D) -> (B, D, M)
        S_t = S_norm.transpose(1, 2)  # (B, d_inner, M)
        S_conv = self.mode_conv1(S_t)  # (B, 4*d_inner, M)
        S_conv = self.gelu(S_conv)
        S_conv = self.mode_conv2(S_conv)  # (B, d_inner, M)
        S_mixed = S_conv.transpose(1, 2)  # (B, M, d_inner)

        # 5) Mode -> token: Y' = H * S_mixed (FUSED with einsum)
        Y_inner = torch.einsum("bnm,bmd->bnd", h, S_mixed)  # (B, N, d_inner)

        # 6) Project back to model dim
        y = self.w_out(Y_inner)  # (B, N, d_model)
        return y


class FockModeAttention(nn.Module):
    """
    Original Fock-Mode Attention (kept for compatibility).
    For better performance, use FastFockModeAttention.
    """
    def __init__(self, d_model: int, d_inner: int, num_modes: int):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_inner
        self.num_modes = num_modes

        # token -> inner
        self.w_in = nn.Linear(d_model, d_inner)

        # emission / absorption projections
        self.w_g = nn.Linear(d_model, num_modes)
        self.w_h = nn.Linear(d_model, num_modes)

        # mode interaction: simple MLP with shared weights across modes
        self.mode_ln = nn.LayerNorm(d_inner)
        self.mode_ff = nn.Sequential(
            nn.Linear(d_inner, 4 * d_inner),
            nn.GELU(),
            nn.Linear(4 * d_inner, d_inner),
        )

        # inner -> output
        self.w_out = nn.Linear(d_inner, d_model)

    def forward(self, x):
        """
        x: (B, N, d_model)
        """
        B, N, D = x.shape
        assert D == self.d_model

        # 1) Token -> inner space
        z = self.w_in(x)  # (B, N, d_inner)

        # 2) Emission / absorption coefficients
        g_logits = self.w_g(x)
        h_logits = self.w_h(x)
        g = F.softmax(g_logits, dim=-1)
        h = F.softmax(h_logits, dim=-1)

        # 3) Token -> mode: S = G^T Z
        S = torch.matmul(g.transpose(1, 2), z)

        # 4) Mode interaction (nonlinear, per mode)
        S_norm = self.mode_ln(S)
        S_mixed = self.mode_ff(S_norm)

        # 5) Mode -> token: Y' = H * S_mixed
        Y_inner = torch.matmul(h, S_mixed)

        # 6) Project back to model dim
        y = self.w_out(Y_inner)
        return y
