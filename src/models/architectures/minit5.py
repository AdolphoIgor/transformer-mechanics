import torch
import torch.nn as nn
import torch.nn.functional as F
from ..layers.blocks import DecoderCrossBlock, TransformerBlock


class MiniT5(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        n_embd: int = 128,
        n_head: int = 4,
        n_layer: int = 4,
        block_size: int = 128,
        dropout: float = 0.3,
        activation: str = "GELU",
        weight_tying: bool = True,
        init_std: float = 0.02,
        pad_token_id: int = 0,
    ):
        super().__init__()
        self.block_size = block_size
        self.pad_token_id = pad_token_id

        self.shared_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)

        self.encoder = nn.ModuleList(
            [
                TransformerBlock(
                    n_embd=n_embd,
                    n_head=n_head,
                    block_size=block_size,
                    dropout=dropout,
                    activation=activation,
                    is_causal=False,
                )
                for _ in range(n_layer)
            ]
        )

        self.decoder = nn.ModuleList(
            [
                DecoderCrossBlock(
                    n_embd=n_embd,
                    n_head=n_head,
                    block_size=block_size,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(n_layer)
            ]
        )

        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        if weight_tying:
            self.lm_head.weight = self.shared_embedding.weight

        if init_std is not None:
            self.apply(lambda m: self._init_weights(m, init_std))

    def _init_weights(self, module: nn.Module, std: float):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if hasattr(module, "bias") and module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def forward(
        self,
        idx_enc: torch.Tensor,
        idx_dec: torch.Tensor,
        targets: torch.Tensor = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        device = idx_enc.device
        B_enc, T_enc = idx_enc.shape
        B_dec, T_dec = idx_dec.shape

        # Passagem pelo Encoder
        enc_pos = torch.arange(T_enc, device=device)
        enc_x = self.shared_embedding(idx_enc) + self.position_embedding(
            enc_pos
        )
        for block in self.encoder:
            enc_x = block(enc_x)

        # Passagem pelo Decoder com Cross-Attention
        dec_pos = torch.arange(T_dec, device=device)
        dec_x = self.shared_embedding(idx_dec) + self.position_embedding(
            dec_pos
        )
        for block in self.decoder:
            dec_x = block(dec_x, enc_output=enc_x)

        logits = self.lm_head(self.ln_f(dec_x))

        loss = None
        if targets is not None:
            vocab_size = logits.shape[-1]
            loss = F.cross_entropy(
                logits.view(-1, vocab_size),
                targets.view(-1),
                ignore_index=self.pad_token_id,
            )
        return logits, loss