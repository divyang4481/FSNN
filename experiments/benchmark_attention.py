import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from core.attention import FockModeAttention

class StandardAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert self.head_dim * num_heads == d_model
        
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        
        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Use SDPA (FlashAttention if available/supported)
        out = F.scaled_dot_product_attention(q, k, v)
        
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.out_proj(out)

def benchmark(module, x, name, num_iters=100):
    # Warmup
    for _ in range(10):
        _ = module(x)
    torch.cuda.synchronize()
    
    start = time.time()
    for _ in range(num_iters):
        _ = module(x)
    torch.cuda.synchronize()
    end = time.time()
    
    avg_time = (end - start) / num_iters * 1000 # ms
    print(f"{name}: {avg_time:.4f} ms")
    return avg_time

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Benchmarking on {device}")
    
    B = 32
    N = 512
    D = 256
    
    x = torch.randn(B, N, D, device=device)
    
    # 1. Standard Attention (SDPA)
    std_attn = StandardAttention(d_model=D, num_heads=8).to(device)
    benchmark(std_attn, x, "Standard Attention (SDPA)")
    
    # 2. Fock-Mode Attention
    # Num modes 16, 32, 64
    for m in [16, 32, 64]:
        fma = FockModeAttention(d_model=D, d_inner=D, num_modes=m).to(device)
        benchmark(fma, x, f"Fock-Mode Attention (M={m})")

if __name__ == "__main__":
    main()
