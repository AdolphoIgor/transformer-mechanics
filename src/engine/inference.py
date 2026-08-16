import torch
import torch.nn.functional as F


@torch.no_grad()
def generate_autoregressive(
    model,
    idx_start: torch.Tensor,
    max_new_tokens: int,
    block_size: int,
    temperature: float = 0.7,
) -> torch.Tensor:
    model.eval()
    idx = idx_start
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(1e-5, temperature)
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
    model.train()
    return idx


@torch.no_grad()
def generate_seq2seq(
    model,
    idx_enc: torch.Tensor,
    max_new_tokens: int,
    sos_token_id: int,
    eos_token_id: int,
    block_size: int,
    temperature: float = 0.7,
) -> torch.Tensor:
    model.eval()
    device = idx_enc.device
    idx_dec = torch.tensor([[sos_token_id]], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        idx_cond = idx_dec[:, -block_size:]
        logits, _ = model(idx_enc, idx_cond)
        logits = logits[:, -1, :] / max(1e-5, temperature)
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx_dec = torch.cat((idx_dec, idx_next), dim=1)
        if idx_next.item() == eos_token_id:
            break
    model.train()
    return idx_dec