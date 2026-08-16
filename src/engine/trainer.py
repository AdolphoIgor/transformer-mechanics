import os
import torch
from .inference import generate_autoregressive, generate_seq2seq
import wandb


class EngineTrainer:

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        train_loader,
        val_loader,
        tokenizer,
        cfg: dict,
        device: str,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.device = device

        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.checkpoint_dir = cfg.get("checkpoint_dir", "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def evaluate(self) -> float:
        self.model.eval()
        eval_iters = self.cfg.get("eval_iters", 100)
        losses = torch.zeros(eval_iters)

        is_seq2seq = self.cfg["model"].get("architecture") == "encoder_decoder"

        with torch.no_grad():
            for k in range(eval_iters):
                if is_seq2seq:
                    x_enc, x_dec, y = self.val_loader.get_batch()
                    _, loss = self.model(x_enc, x_dec, y)
                else:
                    x, y = self.val_loader.get_batch()
                    _, loss = self.model(x, y)
                losses[k] = loss.item()

        self.model.train()
        return losses.mean().item()

    def train(self):
        max_iters = self.cfg["train"]["max_iters"]
        eval_interval = self.cfg["train"]["eval_interval"]
        patience = self.cfg["train"]["early_stopping_patience"]
        is_seq2seq = self.cfg["model"].get("architecture") == "encoder_decoder"
        model_name = self.cfg["model"]["name"]

        print(
            f"Iniciando treinamento deterministico: {model_name} no device: {self.device}"
        )

        for step in range(max_iters):
            lr = self.scheduler.get_lr(step)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            if is_seq2seq:
                x_enc, x_dec, y = self.train_loader.get_batch()
                _, loss = self.model(x_enc, x_dec, y)
            else:
                x, y = self.train_loader.get_batch()
                _, loss = self.model(x, y)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.cfg["train"].get("grad_clip_norm", 1.0),
            )
            self.optimizer.step()

            if step % eval_interval == 0 or step == max_iters - 1:
                val_loss = self.evaluate()
                wandb.log(
                    {
                        "step": step,
                        "train/loss": loss.item(),
                        "val/loss": val_loss,
                        "train/learning_rate": lr,
                    }
                )

                print(
                    f"Passo {step:05d} | Train: {loss.item():.4f} | Val: {val_loss:.4f} | LR: {lr:.2e}"
                )

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.patience_counter = 0

                    save_path = os.path.join(
                        self.checkpoint_dir, f"{model_name}_best.pt"
                    )
                    torch.save(
                        {
                            "step": step,
                            "model_state_dict": self.model.state_dict(),
                            "optimizer_state_dict": self.optimizer.state_dict(),
                            "val_loss": self.best_val_loss,
                            "config": self.cfg,
                        },
                        save_path,
                    )
                    print(f"   [Snapshot recordista salvo: {save_path}]")
                else:
                    self.patience_counter += 1
                    if self.patience_counter >= patience:
                        print(
                            f"EARLY STOPPING: Limiar de paciencia atingido no passo {step}."
                        )
                        break