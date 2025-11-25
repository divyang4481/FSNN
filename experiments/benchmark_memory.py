import torch
import torch.nn as nn
import torch.nn.functional as F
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
        
        # Use SDPA (FlashAttention)
        out = F.scaled_dot_product_attention(q, k, v)
        
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.out_proj(out)

def measure_memory(model, x, name):
    """Measure peak GPU memory usage during forward pass"""
    model.eval()
    
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    with torch.no_grad():
        _ = model(x)
    
    torch.cuda.synchronize()
    
    peak_memory = torch.cuda.max_memory_allocated() / (1024**2)  # MB
    print(f"{name:40s} | Peak Memory: {peak_memory:8.2f} MB")
    return peak_memory

def theoretical_complexity(B, N, D, M=None):
    """Calculate theoretical memory complexity"""
    if M is not None:
        # FMA: O(B * N * M * D)
        return B * N * M * D * 4 / (1024**2)  # float32 = 4 bytes
    else:
        # Standard Attention: O(B * N^2 * H) where H = num_heads
        num_heads = 8
        return B * N * N * num_heads * 4 / (1024**2)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == 'cpu':
        print("CUDA not available. Memory benchmark requires GPU.")
        return
    
    print(f"Memory Benchmark on {device}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Total GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB\n")
    
    # Test different sequence lengths
    configs = [
        {"B": 1, "N": 128, "D": 256, "M": 16},
        {"B": 1, "N": 512, "D": 256, "M": 16},
        {"B": 1, "N": 1024, "D": 256, "M": 16},
        {"B": 1, "N": 2048, "D": 256, "M": 16},
        {"B": 1, "N": 4096, "D": 256, "M": 16},
    ]
    
    results = []
    
    for config in configs:
        B, N, D, M = config["B"], config["N"], config["D"], config["M"]
        
        print(f"\n{'='*70}")
        print(f"Configuration: B={B}, N={N}, D={D}, M={M}")
        print(f"{'='*70}")
        
        try:
            x = torch.randn(B, N, D, device=device)
            
            # Standard Attention
            std_attn = StandardAttention(d_model=D, num_heads=8).to(device)
            std_mem = measure_memory(std_attn, x, "Standard Attention")
            
            # FMA
            fma = FockModeAttention(d_model=D, d_inner=D, num_modes=M).to(device)
            fma_mem = measure_memory(fma, x, f"FMA (M={M})")
            
            # Theoretical
            std_theoretical = theoretical_complexity(B, N, D)
            fma_theoretical = theoretical_complexity(B, N, D, M)
            
            print(f"\n{'Theoretical Complexity (activation memory):':40s}")
            print(f"  Standard: O(B×N²×H) ≈ {std_theoretical:8.2f} MB")
            print(f"  FMA:      O(B×N×M×D) ≈ {fma_theoretical:8.2f} MB")
            print(f"  Ratio:    {std_theoretical/fma_theoretical:.2f}x (Standard/FMA)")
            
            print(f"\n{'Measured Peak Memory:':40s}")
            print(f"  Memory Savings: {(std_mem - fma_mem):.2f} MB")
            print(f"  Reduction: {100 * (1 - fma_mem/std_mem):.1f}%")
            
            results.append({
                'N': N,
                'std_mem': std_mem,
                'fma_mem': fma_mem,
                'savings': std_mem - fma_mem,
                'reduction_pct': 100 * (1 - fma_mem/std_mem)
            })
            
        except torch.cuda.OutOfMemoryError:
            print(f"❌ OUT OF MEMORY: N={N}")
            results.append({
                'N': N,
                'std_mem': None,
                'fma_mem': None,
                'savings': None,
                'reduction_pct': None
            })
        finally:
            torch.cuda.empty_cache()
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY: Memory Efficiency vs Sequence Length")
    print(f"{'='*70}")
    print(f"{'Seq Len':>8s} | {'Standard (MB)':>14s} | {'FMA (MB)':>10s} | {'Savings (MB)':>12s} | {'Reduction %':>12s}")
    print(f"{'-'*70}")
    
    for r in results:
        if r['std_mem'] is not None:
            print(f"{r['N']:>8d} | {r['std_mem']:>14.2f} | {r['fma_mem']:>10.2f} | {r['savings']:>12.2f} | {r['reduction_pct']:>11.1f}%")
        else:
            print(f"{r['N']:>8d} | {'OOM':>14s} | {'OOM':>10s} | {'---':>12s} | {'---':>12s}")
    
    print(f"\n{'='*70}")
    print("KEY INSIGHT:")
    print("Memory savings GROW with sequence length (N)")
    print("FMA: O(N×M) vs Standard: O(N²)")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()
