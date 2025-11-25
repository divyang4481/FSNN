import torch
import torch.nn as nn
from core.layers import FMAEncoderBlock

class FMAEncoderModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, num_layers: int = 4,
                 num_modes: int = 16, max_len: int = 256, num_classes: int = 2):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)

        self.layers = nn.ModuleList([
            FMAEncoderBlock(d_model=d_model, num_modes=num_modes)
            for _ in range(num_layers)
        ])

        self.cls_head = nn.Linear(d_model, num_classes)

    def forward(self, input_ids):
        # input_ids: (B, N)
        B, N = input_ids.shape
        device = input_ids.device

        pos_ids = torch.arange(N, device=device).unsqueeze(0).expand(B, N)

        x = self.token_emb(input_ids) + self.pos_emb(pos_ids)

        for layer in self.layers:
            x = layer(x)

        # simple CLS-style pooling: mean over sequence
        pooled = x.mean(dim=1)  # (B, d_model)
        logits = self.cls_head(pooled)
        return logits
