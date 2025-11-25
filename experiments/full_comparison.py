import torch
import time
import os
from models.fma_model import FMAEncoderModel
from models.baseline_model import StandardTransformerModel

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def measure_latency(model, input_shape, device, num_iters=100):
    model.eval()
    x = torch.randint(0, 1000, input_shape).to(device)
    
    # Warmup
    for _ in range(10):
        with torch.no_grad():
            _ = model(x)
    torch.cuda.synchronize()
    
    start = time.time()
    for _ in range(num_iters):
        with torch.no_grad():
            _ = model(x)
    torch.cuda.synchronize()
    end = time.time()
    
    return (end - start) / num_iters * 1000 # ms

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Comparing models on {device}")
    
    # Config matching train_tiny.py
    vocab_size = 1000
    max_len = 64
    d_model = 128
    num_layers = 2
    num_modes = 16
    nhead = 4
    num_classes = 2
    
    # Load Models
    teacher = StandardTransformerModel(vocab_size, d_model, num_layers, nhead, max_len, num_classes).to(device)
    student = FMAEncoderModel(vocab_size, d_model, num_layers, num_modes, max_len, num_classes).to(device)
    
    if os.path.exists("checkpoints/teacher.pt"):
        teacher.load_state_dict(torch.load("checkpoints/teacher.pt"))
        print("Loaded Teacher checkpoint")
        
    if os.path.exists("checkpoints/student_kd.pt"):
        student.load_state_dict(torch.load("checkpoints/student_kd.pt"))
        print("Loaded Student checkpoint (Synthetic KD)")
    elif os.path.exists("checkpoints/student_fma_distilled.pt"):
        student.load_state_dict(torch.load("checkpoints/student_fma_distilled.pt"))
        print("Loaded Student checkpoint (Real Distillation)")

    print("\n--- Model Statistics ---")
    t_params = count_parameters(teacher)
    s_params = count_parameters(student)
    print(f"Teacher Params: {t_params:,}")
    print(f"Student Params: {s_params:,}")
    print(f"Reduction: {100 * (1 - s_params/t_params):.2f}% fewer parameters")
    
    print("\n--- Latency Benchmark (Batch Size 1) ---")
    t_lat = measure_latency(teacher, (1, 64), device)
    s_lat = measure_latency(student, (1, 64), device)
    print(f"Teacher: {t_lat:.4f} ms")
    print(f"Student: {s_lat:.4f} ms")
    print(f"Speedup: {t_lat/s_lat:.2f}x")
    
    print("\n--- Latency Benchmark (Batch Size 32) ---")
    t_lat_b = measure_latency(teacher, (32, 64), device)
    s_lat_b = measure_latency(student, (32, 64), device)
    print(f"Teacher: {t_lat_b:.4f} ms")
    print(f"Student: {s_lat_b:.4f} ms")
    print(f"Speedup: {t_lat_b/s_lat_b:.2f}x")

if __name__ == "__main__":
    main()
