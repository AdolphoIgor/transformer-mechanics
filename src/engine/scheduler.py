import math


class CosineWarmupScheduler:

    def __init__(
        self,
        learning_rate: float,
        min_lr: float,
        warmup_iters: int,
        max_iters: int,
    ):
        self.lr = learning_rate
        self.min_lr = min_lr
        self.warmup_iters = warmup_iters
        self.max_iters = max_iters

    def get_lr(self, it: int) -> float:
        if it < self.warmup_iters:
            return self.lr * it / max(1, self.warmup_iters)
        if it > self.max_iters:
            return self.min_lr
        decay_ratio = (it - self.warmup_iters) / max(
            1, (self.max_iters - self.warmup_iters)
        )
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return self.min_lr + coeff * (self.lr - self.min_lr)