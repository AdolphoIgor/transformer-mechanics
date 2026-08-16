import torch
import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(
        self,
        n_embd: int,
        dropout: float = 0.1,
        activation: str = "GELU",
        expansion_factor: int = 4,
    ):
        super().__init__()
        act_layer = nn.GELU() if activation.upper() == "GELU" else nn.ReLU()
        self.net = nn.Sequential(
            nn.Linear(n_embd, expansion_factor * n_embd),
            act_layer,
            nn.Linear(expansion_factor * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)