import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from models.fma_model import FMAEncoderModel
from models.baseline_model import StandardTransformerModel
from data.synthetic import get_dataloader
import time

def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    return total_loss / total, correct / total

def train_kd_epoch(student, teacher, dataloader, optimizer, criterion, device, T=4.0, alpha=0.5):
    student.train()
    teacher.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        with torch.no_grad():
            teacher_logits = teacher(inputs)
        
        optimizer.zero_grad()
        student_logits = student(inputs)
        
        # KD Loss
        loss_soft = nn.KLDivLoss(reduction='batchmean')(
            F.log_softmax(student_logits / T, dim=1),
            F.softmax(teacher_logits / T, dim=1)
        ) * (T * T)
        
        loss_hard = criterion(student_logits, labels)
        
        loss = alpha * loss_soft + (1.0 - alpha) * loss_hard
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(student_logits.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    return total_loss / total, correct / total

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return total_loss / total, correct / total

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Hyperparameters
    vocab_size = 1000
    max_len = 64
    d_model = 128
    num_layers = 2
    num_modes = 16
    nhead = 4
    num_classes = 2
    batch_size = 32
    epochs = 5
    lr = 1e-3
    
    # Data
    train_loader = get_dataloader(vocab_size, max_len, batch_size, num_samples=2000)
    test_loader = get_dataloader(vocab_size, max_len, batch_size, num_samples=500)
    
    # 1. Train Teacher (Baseline)
    print("\n--- Training Teacher (Standard Transformer) ---")
    teacher = StandardTransformerModel(vocab_size, d_model, num_layers, nhead, max_len, num_classes).to(device)
    optimizer_t = optim.AdamW(teacher.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        loss, acc = train_one_epoch(teacher, train_loader, optimizer_t, criterion, device)
        val_loss, val_acc = evaluate(teacher, test_loader, criterion, device)
        print(f"Epoch {epoch+1}/{epochs}: Train Loss={loss:.4f}, Acc={acc:.4f} | Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
    
    torch.save(teacher.state_dict(), "checkpoints/teacher.pt")
    
    # 2. Train Student (FMA) with KD
    print("\n--- Training Student (FMA) with KD ---")
    student_kd = FMAEncoderModel(vocab_size, d_model, num_layers, num_modes, max_len, num_classes).to(device)
    optimizer_s_kd = optim.AdamW(student_kd.parameters(), lr=lr)
    
    for epoch in range(epochs):
        loss, acc = train_kd_epoch(student_kd, teacher, train_loader, optimizer_s_kd, criterion, device)
        val_loss, val_acc = evaluate(student_kd, test_loader, criterion, device)
        print(f"Epoch {epoch+1}/{epochs}: Train Loss={loss:.4f}, Acc={acc:.4f} | Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
        
    torch.save(student_kd.state_dict(), "checkpoints/student_kd.pt")
        
    print("\n--- Final Comparison ---")
    print("Teacher (Transformer):")
    _, t_acc = evaluate(teacher, test_loader, criterion, device)
    print(f"  Accuracy: {t_acc:.4f}")
    
    print("Student (FMA) with KD:")
    _, s_kd_acc = evaluate(student_kd, test_loader, criterion, device)
    print(f"  Accuracy: {s_kd_acc:.4f}")

if __name__ == "__main__":
    main()
