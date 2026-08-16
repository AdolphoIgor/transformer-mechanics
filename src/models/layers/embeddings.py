import torch
import torch.nn as nn


class TransformerEmbeddings(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        n_embd: int,
        block_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        device = idx.device
        pos = torch.arange(T, device=device)
        x = self.token_embedding(idx) + self.position_embedding(pos)
        return self.dropout(x)