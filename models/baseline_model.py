import torch
import torch.nn as nn

class StandardTransformerModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, num_layers: int = 4,
                 nhead: int = 4, max_len: int = 256, num_classes: int = 2, dim_feedforward: int = 1024):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.cls_head = nn.Linear(d_model, num_classes)

    def forward(self, input_ids):
        # input_ids: (B, N)
        B, N = input_ids.shape
        device = input_ids.device

        pos_ids = torch.arange(N, device=device).unsqueeze(0).expand(B, N)

        x = self.token_emb(input_ids) + self.pos_emb(pos_ids)
        
        # Transformer Encoder
        x = self.transformer_encoder(x)

        # simple CLS-style pooling: mean over sequence
        pooled = x.mean(dim=1)  # (B, d_model)
        logits = self.cls_head(pooled)
        return logits
