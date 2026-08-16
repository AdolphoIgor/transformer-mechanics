import torch.nn as nn
from .architectures.bigram import BigramLanguageModel
from .architectures.minibert import MiniBERT
from .architectures.minigpt import MiniGPT
from .architectures.minit5 import MiniT5


class ModelFactory:

    @staticmethod
    def build(
        model_cfg: dict, vocab_size: int, pad_token_id: int = 0
    ) -> nn.Module:
        arch = model_cfg.get("architecture")

        if arch == "bigram":
            return BigramLanguageModel(vocab_size=vocab_size)

        if arch == "decoder_only":
            return MiniGPT(
                vocab_size=vocab_size,
                n_embd=model_cfg.get("n_embd", 128),
                n_head=model_cfg.get("n_head", 4),
                n_layer=model_cfg.get("n_layer", 4),
                block_size=model_cfg.get("block_size", 256),
                dropout=model_cfg.get("dropout", 0.2),
                activation=model_cfg.get("activation", "GELU"),
                weight_tying=model_cfg.get("weight_tying", True),
                init_std=model_cfg.get("init_std", 0.02),
            )

        if arch == "encoder_only":
            return MiniBERT(
                vocab_size=vocab_size,
                n_embd=model_cfg.get("n_embd", 128),
                n_head=model_cfg.get("n_head", 4),
                n_layer=model_cfg.get("n_layer", 3),
                block_size=model_cfg.get("block_size", 128),
                dropout=model_cfg.get("dropout", 0.1),
                activation=model_cfg.get("activation", "GELU"),
                weight_tying=model_cfg.get("weight_tying", True),
                init_std=model_cfg.get("init_std", 0.02),
            )

        if arch == "encoder_decoder":
            return MiniT5(
                vocab_size=vocab_size,
                n_embd=model_cfg.get("n_embd", 128),
                n_head=model_cfg.get("n_head", 4),
                n_layer=model_cfg.get("n_layer", 4),
                block_size=model_cfg.get("block_size", 128),
                dropout=model_cfg.get("dropout", 0.3),
                activation=model_cfg.get("activation", "GELU"),
                weight_tying=model_cfg.get("weight_tying", True),
                init_std=model_cfg.get("init_std", 0.02),
                pad_token_id=pad_token_id,
            )

        raise ValueError(f"Arquitetura desconhecida: {arch}")