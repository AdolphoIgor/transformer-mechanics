import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionHead(nn.Module):

    def __init__(
        self,
        n_embd: int,
        head_size: int,
        block_size: int,
        dropout: float = 0.1,
        is_causal: bool = True,
        is_cross: bool = False,
    ):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.is_causal = is_causal
        self.is_cross = is_cross

        if self.is_causal:
            self.register_buffer(
                "tril", torch.tril(torch.ones(block_size, block_size))
            )

    def forward(self, x: torch.Tensor, enc_output: torch.Tensor = None):
        B, T, C = x.shape
        q = self.query(x)

        # Se for Cross-Attention (T5 Decoder), K e V vêm do Encoder
        if self.is_cross and enc_output is not None:
            k = self.key(enc_output)
            v = self.value(enc_output)
            T_k = enc_output.shape[1]
        else:
            k = self.key(x)
            v = self.value(x)
            T_k = T

        # Scaled Dot-Product Attention
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)

        # Máscara Causal (se for GPT ou Self-Attn do T5 Decoder)
        if self.is_causal:
            wei = wei.masked_fill(self.tril[:T, :T_k] == 0, float("-inf"))

        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        return wei @ v


class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.1,
        is_causal: bool = True,
        is_cross: bool = False,
    ):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [
                AttentionHead(
                    n_embd, head_size, block_size, dropout, is_causal, is_cross
                )
                for _ in range(n_head)
            ]
        )
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, enc_output: torch.Tensor = None):
        out = torch.cat([h(x, enc_output) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))