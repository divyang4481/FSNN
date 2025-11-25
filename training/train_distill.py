import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
from datasets import load_dataset
from models.fma_model import FMAEncoderModel
import os

def train_kd_epoch(student, teacher, dataloader, optimizer, criterion, device, T=4.0, alpha=0.5):
    student.train()
    teacher.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        with torch.no_grad():
            # Teacher forward
            teacher_outputs = teacher(input_ids=input_ids, attention_mask=attention_mask)
            teacher_logits = teacher_outputs.logits
        
        optimizer.zero_grad()
        # Student forward (ignoring attention_mask for now in simple FMA, or we should add it)
        # TODO: Add attention mask support to FMA
        student_logits = student(input_ids)
        
        # KD Loss
        loss_soft = nn.KLDivLoss(reduction='batchmean')(
            F.log_softmax(student_logits / T, dim=1),
            F.softmax(teacher_logits / T, dim=1)
        ) * (T * T)
        
        loss_hard = criterion(student_logits, labels)
        
        loss = alpha * loss_soft + (1.0 - alpha) * loss_hard
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * input_ids.size(0)
        _, predicted = torch.max(student_logits.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    return total_loss / total, correct / total

def evaluate(model, dataloader, criterion, device, is_hf=False):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            
            if is_hf:
                attention_mask = batch['attention_mask'].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
            else:
                logits = model(input_ids)
                
            loss = criterion(logits, labels)
            total_loss += loss.item() * input_ids.size(0)
            _, predicted = torch.max(logits.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return total_loss / total, correct / total

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load Teacher (Pre-trained BERT-Tiny)
    # "prajjwal1/bert-tiny" is L=2, H=128
    teacher_name = "prajjwal1/bert-tiny" 
    print(f"Loading Teacher: {teacher_name}")
    tokenizer = AutoTokenizer.from_pretrained(teacher_name)
    teacher = AutoModelForSequenceClassification.from_pretrained(teacher_name, num_labels=2).to(device)
    
    # Freeze teacher
    for param in teacher.parameters():
        param.requires_grad = False
        
    # 2. Load Data (IMDb - small subset for demo)
    print("Loading IMDb dataset...")
    dataset = load_dataset("imdb")
    
    # Tokenize
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)
    
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    tokenized_datasets = tokenized_datasets.remove_columns(["text"])
    tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
    tokenized_datasets.set_format("torch")
    
    # Subsample for speed
    train_dataset = tokenized_datasets["train"].shuffle(seed=42).select(range(2000))
    test_dataset = tokenized_datasets["test"].shuffle(seed=42).select(range(500))
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=data_collator)
    test_loader = DataLoader(test_dataset, batch_size=32, collate_fn=data_collator)
    
    # 3. Initialize Student (FMA)
    # Match Teacher dims: d_model=128
    print("Initializing Student (FMA)...")
    student = FMAEncoderModel(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        num_layers=2,
        num_modes=32, # Give it some capacity
        max_len=128, # Match tokenizer max_length
        num_classes=2
    ).to(device)
    
    optimizer = optim.AdamW(student.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss()
    
    # 4. Baseline Evaluation
    print("Evaluating Teacher...")
    t_loss, t_acc = evaluate(teacher, test_loader, criterion, device, is_hf=True)
    print(f"Teacher Accuracy: {t_acc:.4f}")
    
    # 5. Train Student
    epochs = 10  # Increased for production training
    print(f"\nStarting KD Training for {epochs} epochs...")
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        loss, acc = train_kd_epoch(student, teacher, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(student, test_loader, criterion, device, is_hf=False)
        print(f"Epoch {epoch+1}/{epochs}: Train Loss={loss:.4f}, Acc={acc:.4f} | Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            if not os.path.exists("checkpoints"):
                os.makedirs("checkpoints")
            torch.save(student.state_dict(), "checkpoints/student_fma_distilled.pt")
            print(f"  → Saved best model (val_acc={val_acc:.4f})")
        
    # Save final model
    torch.save(student.state_dict(), "checkpoints/student_fma_distilled_final.pt")
    print(f"\nTraining complete!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Saved models:")
    print(f"  - checkpoints/student_fma_distilled.pt (best)")
    print(f"  - checkpoints/student_fma_distilled_final.pt (final)")

if __name__ == "__main__":
    main()
