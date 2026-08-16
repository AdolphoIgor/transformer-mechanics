import torch


class CausalDataset:

    def __init__(
        self,
        token_ids: list[int],
        block_size: int,
        batch_size: int,
        device: str,
    ):
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        ix = torch.randint(
            len(self.data) - self.block_size, (self.batch_size,)
        )
        x = torch.stack([self.data[i : i + self.block_size] for i in ix])
        y = torch.stack(
            [self.data[i + 1 : i + self.block_size + 1] for i in ix]
        )
        return x.to(self.device), y.to(self.device)