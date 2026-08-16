from .base import BaseTokenizer


class CharacterTokenizer(BaseTokenizer):

    def __init__(self, corpus: str, special_tokens: list[str] = None):
        self.special_tokens = special_tokens or []
        chars = sorted(list(set(corpus)))

        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.base_vocab_size = len(chars)

        for idx, token in enumerate(self.special_tokens):
            token_id = self.base_vocab_size + idx
            self.stoi[token] = token_id
            self.itos[token_id] = token

        self.vocab_size = len(self.stoi)

    def encode(self, text: str) -> list[int]:
        tokens = []
        i = 0
        while i < len(text):
            matched_special = False
            for spec in self.special_tokens:
                if text[i : i + len(spec)] == spec:
                    tokens.append(self.stoi[spec])
                    i += len(spec)
                    matched_special = True
                    break
            if not matched_special:
                tokens.append(self.stoi.get(text[i], 0))
                i += 1
        return tokens

    def decode(self, token_ids: list[int]) -> str:
        return "".join([self.itos.get(idx, "") for idx in token_ids])

    def get_vocab_size(self) -> int:
        return self.vocab_size