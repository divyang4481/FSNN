import torch
from torch.utils.data import Dataset, DataLoader
import random

class SyntheticTextDataset(Dataset):
    def __init__(self, vocab_size=1000, max_len=64, num_samples=1000, num_classes=2):
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.data = []
        
        for _ in range(num_samples):
            # Generate random label
            label = torch.randint(0, num_classes, (1,)).item()
            
            # Generate random sequence
            seq_len = random.randint(10, max_len)
            seq = torch.randint(4, vocab_size, (seq_len,)) # Start from 4 to reserve special tokens
            
            # Inject signal
            # If label 0, ensure token 1 is present, token 2 is NOT
            # If label 1, ensure token 2 is present, token 1 is NOT
            
            # Create a writable copy or list
            seq_list = seq.tolist()
            
            if label == 0:
                # Insert token 1 at random position
                insert_pos = random.randint(0, len(seq_list)-1)
                seq_list[insert_pos] = 1
                # Ensure no token 2
                seq_list = [x if x != 2 else 3 for x in seq_list]
            else:
                # Insert token 2 at random position
                insert_pos = random.randint(0, len(seq_list)-1)
                seq_list[insert_pos] = 2
                # Ensure no token 1
                seq_list = [x if x != 1 else 3 for x in seq_list]
                
            seq = torch.tensor(seq_list, dtype=torch.long)
            
            # Pad to max_len
            padded_seq = torch.zeros(max_len, dtype=torch.long)
            padded_seq[:seq_len] = seq
            
            self.data.append((padded_seq, label))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx]

def get_dataloader(vocab_size=1000, max_len=64, batch_size=32, num_samples=1000):
    dataset = SyntheticTextDataset(vocab_size, max_len, num_samples)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
