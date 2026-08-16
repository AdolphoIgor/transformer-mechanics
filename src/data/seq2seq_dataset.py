import torch


class Seq2SeqDataset:

    def __init__(
        self,
        pairs: list[tuple[list[int], list[int]]],
        block_size: int,
        batch_size: int,
        pad_token_id: int,
        sos_token_id: int,
        device: str,
    ):
        self.pairs = pairs
        self.block_size = block_size
        self.batch_size = batch_size
        self.pad_token_id = pad_token_id
        self.sos_token_id = sos_token_id
        self.device = device

    def _pad(self, seq: list[int]) -> list[int]:
        return (seq + [self.pad_token_id] * (self.block_size - len(seq)))[
            : self.block_size
        ]

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ix = torch.randint(len(self.pairs), (self.batch_size,))
        x_enc_list, x_dec_list, y_list = [], [], []

        for i in ix:
            src, tgt = self.pairs[i]
            src_padded = self._pad(src)
            tgt_padded = self._pad(tgt)

            # Teacher Forcing: inicia com SOS e descarta o último token
            dec_input = [self.sos_token_id] + tgt_padded[:-1]

            x_enc_list.append(src_padded)
            x_dec_list.append(dec_input)
            y_list.append(tgt_padded)

        x_enc = torch.tensor(x_enc_list, dtype=torch.long, device=self.device)
        x_dec = torch.tensor(x_dec_list, dtype=torch.long, device=self.device)
        y = torch.tensor(y_list, dtype=torch.long, device=self.device)

        return x_enc, x_dec, y