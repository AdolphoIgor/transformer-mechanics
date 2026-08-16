import torch
import torch.nn as nn
from .attention import MultiHeadAttention
from .feedforward import FeedForward


class TransformerBlock(nn.Module):

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.1,
        activation: str = "GELU",
        is_causal: bool = True,
    ):
        super().__init__()
        self.sa = MultiHeadAttention(
            n_embd=n_embd,
            n_head=n_head,
            block_size=block_size,
            dropout=dropout,
            is_causal=is_causal,
            is_cross=False,
        )
        self.ffwd = FeedForward(
            n_embd=n_embd, dropout=dropout, activation=activation
        )
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class DecoderCrossBlock(nn.Module):

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.1,
        activation: str = "GELU",
    ):
        super().__init__()
        self.sa = MultiHeadAttention(
            n_embd=n_embd,
            n_head=n_head,
            block_size=block_size,
            dropout=dropout,
            is_causal=True,
            is_cross=False,
        )
        self.ca = MultiHeadAttention(
            n_embd=n_embd,
            n_head=n_head,
            block_size=block_size,
            dropout=dropout,
            is_causal=False,
            is_cross=True,
        )
        self.ffwd = FeedForward(
            n_embd=n_embd, dropout=dropout, activation=activation
        )
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ln3 = nn.LayerNorm(n_embd)

    def forward(
        self, x: torch.Tensor, enc_output: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.sa(self.ln1(x))
        x = x + self.ca(self.ln2(x), enc_output=enc_output)
        x = x + self.ffwd(self.ln3(x))
        return x