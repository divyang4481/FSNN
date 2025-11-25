import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from core.attention import FockModeAttention, FastFockModeAttention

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

def benchmark(module, x, name, num_iters=100, use_amp=False):
    module.eval()
    
    # Warmup
    for _ in range(10):
        with torch.no_grad():
            if use_amp:
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    _ = module(x)
            else:
                _ = module(x)
    torch.cuda.synchronize()
    
    start = time.time()
    for _ in range(num_iters):
        with torch.no_grad():
            if use_amp:
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    _ = module(x)
            else:
                _ = module(x)
    torch.cuda.synchronize()
    end = time.time()
    
    avg_time = (end - start) / num_iters * 1000 # ms
    print(f"{name}: {avg_time:.4f} ms")
    return avg_time

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Benchmarking on {device}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA version: {torch.version.cuda}\n")
    
    # Test configurations
    configs = [
        {"B": 32, "N": 512, "D": 256, "name": "Medium (B=32, N=512, D=256)"},
        {"B": 1, "N": 512, "D": 256, "name": "Single sample (B=1, N=512, D=256)"},
        {"B": 32, "N": 128, "D": 192, "name": "Tensor-core friendly (B=32, N=128, D=192)"},
    ]
    
    for config in configs:
        B, N, D = config["B"], config["N"], config["D"]
        print(f"\n{'='*60}")
        print(f"{config['name']}")
        print(f"{'='*60}")
        
        x = torch.randn(B, N, D, device=device)
        
        # 1. Standard Attention (SDPA)
        std_attn = StandardAttention(d_model=D, num_heads=8).to(device)
        std_time = benchmark(std_attn, x, "Standard Attention (SDPA)")
        std_time_amp = benchmark(std_attn, x, "Standard Attention (SDPA + AMP)", use_amp=True)
        
        # 2. Original Fock-Mode Attention
        for m in [16, 32]:
            if D % 8 == 0 and m % 8 == 0:  # Only test if tensor-core compatible
                fma_orig = FockModeAttention(d_model=D, d_inner=D, num_modes=m).to(device)
                orig_time = benchmark(fma_orig, x, f"FMA Original (M={m})")
                orig_time_amp = benchmark(fma_orig, x, f"FMA Original (M={m}) + AMP", use_amp=True)
                
                # 3. Fast Fock-Mode Attention (Optimized)
                fma_fast = FastFockModeAttention(d_model=D, d_inner=D, num_modes=m).to(device)
                fast_time = benchmark(fma_fast, x, f"FMA Fast (M={m})")
                fast_time_amp = benchmark(fma_fast, x, f"FMA Fast (M={m}) + AMP", use_amp=True)
                
                print(f"\n  → Speedup (Fast vs Original): {orig_time/fast_time:.2f}x")
                print(f"  → Speedup (Fast+AMP vs SDPA): {std_time/fast_time_amp:.2f}x")

if __name__ == "__main__":
    main()
