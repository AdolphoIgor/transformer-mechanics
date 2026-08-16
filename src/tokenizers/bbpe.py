import os
from tokenizers import ByteLevelBPETokenizer
from .base import BaseTokenizer


class BBPETokenizer(BaseTokenizer):

    def __init__(
        self,
        vocab_size: int = 512,
        special_tokens: list[str] = None,
        artifact_dir: str = None,
    ):
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens or [
            "<s>",
            "<pad>",
            "</s>",
            "<unk>",
            "<mask>",
        ]
        self.artifact_dir = artifact_dir

        if artifact_dir and os.path.exists(
            os.path.join(artifact_dir, "vocab.json")
        ):
            self.tokenizer = ByteLevelBPETokenizer(
                vocab_file=os.path.join(artifact_dir, "vocab.json"),
                merges_file=os.path.join(artifact_dir, "merges.txt"),
            )
        else:
            self.tokenizer = ByteLevelBPETokenizer()

    def train_from_corpus(
        self, text_samples: list[str], save_dir: str = "artifacts/bbpe_512"
    ):
        self.tokenizer.train_from_iterator(
            text_samples,
            vocab_size=self.vocab_size,
            special_tokens=self.special_tokens,
        )
        os.makedirs(save_dir, exist_ok=True)
        self.tokenizer.save_model(save_dir)
        self.artifact_dir = save_dir

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def get_vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def token_to_id(self, token: str) -> int:
        return self.tokenizer.token_to_id(token)