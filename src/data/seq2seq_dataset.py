import torch


class MaskedDataset:

    def __init__(
        self,
        token_ids: list[int],
        block_size: int,
        batch_size: int,
        mask_token_id: int,
        device: str,
        mask_prob: float = 0.15,
    ):
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size
        self.batch_size = batch_size
        self.mask_token_id = mask_token_id
        self.mask_prob = mask_prob
        self.device = device

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        ix = torch.randint(
            len(self.data) - self.block_size, (self.batch_size,)
        )
        y = torch.stack([self.data[i : i + self.block_size] for i in ix])
        x = y.clone()

        # Mascaramento estocástico
        mask_arr = torch.rand(x.shape) < self.mask_prob
        x[mask_arr] = self.mask_token_id

        return x.to(self.device), y.to(self.device)