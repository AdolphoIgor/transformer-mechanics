import argparse
import json
import os
import sys
from dotenv import load_dotenv

load_dotenv()

import torch
from src.data.loader import DataManager
from src.engine.inference import generate_autoregressive, generate_seq2seq
from src.engine.scheduler import CosineWarmupScheduler
from src.models.factory import ModelFactory
from src.tokenization.bbpe import BBPETokenizer
from src.tokenization.char_tokenizer import CharacterTokenizer
import wandb


def load_experiments_registry(config_path: str = "configs/experiments.json") -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def prompt_user_selection(experiments: list[dict]) -> dict:
    print("\n=======================================================")
    print("             NEURAL-MECHANICS TRAINING MENU             ")
    print("=======================================================")
    print(f"{'#':<4} {'ID':<30} {'Model Architecture':<18} {'Dataset'}")
    print("-" * 75)
    for idx, exp in enumerate(experiments, start=1):
        arch = exp["model"].get("architecture", "unknown")
        ds_type = exp["dataset"].get("type", "unknown")
        print(f"[{idx}]  {exp['id']:<30} {arch:<18} {ds_type}")
    print("=" * 75)

    while True:
        try:
            choice = input(f"Select an experiment preset [1-{len(experiments)}] (or 'q' to abort): ").strip()
            if choice.lower() == 'q':
                print("Execution aborted by user.")
                sys.exit(0)
            idx = int(choice) - 1
            if 0 <= idx < len(experiments):
                selected = experiments[idx]
                print(f"\n[+] Selected Experiment: {selected['name']}")
                print(f"[+] Description: {selected['description']}\n")
                return selected
            print(f"Please enter a valid index between 1 and {len(experiments)}.")
        except ValueError:
            print("Invalid input. Enter a valid number.")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Neural-Mechanics Training Engine")
    parser.add_argument("--config", type=str, default="configs/experiments.json", help="Path to experiments.json")
    parser.add_argument("--experiment", type=str, default=None, help="Target experiment ID for headless execution")
    parser.add_argument("--list", action="store_true", help="List all available experiments in registry and exit")
    return parser.parse_args()


def main():
    args = parse_arguments()
    registry = load_experiments_registry(args.config)
    experiments = registry.get("experiments", [])

    if len(experiments) == 0:
        raise ValueError(f"No experiment presets found in {args.config}")

    if args.list:
        print("Available experiments in registry:")
        for exp in experiments:
            print(f" - {exp['id']}: {exp['name']}")
        return

    if args.experiment:
        selected_exp = next((e for e in experiments if e["id"] == args.experiment), None)
        if selected_exp is None:
            raise ValueError(f"Experiment ID '{args.experiment}' not found in {args.config}")
    else:
        selected_exp = prompt_user_selection(experiments)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Executing on hardware device: {device}")

    raw_text = DataManager.load_raw_text(selected_exp["dataset"])
    tok_cfg = selected_exp["tokenizer"]

    if tok_cfg["type"] == "bbpe":
        tokenizer = BBPETokenizer(
            vocab_size=tok_cfg.get("vocab_size", 512),
            special_tokens=tok_cfg.get("special_tokens"),
        )
        tokenizer.train_from_corpus([raw_text])
    else:
        tokenizer = CharacterTokenizer(
            corpus=raw_text,
            special_tokens=tok_cfg.get("special_tokens"),
        )

    vocab_size = tokenizer.get_vocab_size()
    block_size = selected_exp["model"].get("block_size", 128)
    batch_size = selected_exp["training"]["batch_size"]

    train_ds, val_ds = DataManager.create_datasets(
        dataset_cfg=selected_exp["dataset"],
        tokenizer=tokenizer,
        block_size=block_size,
        batch_size=batch_size,
        device=device,
    )

    pad_id = getattr(tokenizer, "pad_token_id", 0)
    model = ModelFactory.build(
        model_cfg=selected_exp["model"],
        vocab_size=vocab_size,
        pad_token_id=pad_id,
    ).to(device)

    train_cfg = selected_exp["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg.get("weight_decay", 0.01),
    )
    scheduler = CosineWarmupScheduler(
        learning_rate=train_cfg["learning_rate"],
        min_lr=train_cfg.get("min_lr", 1e-5),
        warmup_iters=train_cfg.get("warmup_iters", 100),
        max_iters=train_cfg["max_iters"],
    )

    wandb_cfg = selected_exp.get("wandb", {})
    wandb.init(
        project=wandb_cfg.get("project", "neural-mechanics"),
        name=selected_exp["id"],
        config=selected_exp,
        tags=wandb_cfg.get("tags", []),
    )

    best_val_loss = float("inf")
    patience_counter = 0
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    is_seq2seq = selected_exp["model"].get("architecture") == "encoder_decoder"

    print(f"Starting training run: {selected_exp['name']}")

    for step in range(train_cfg["max_iters"]):
        lr = scheduler.get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if is_seq2seq:
            x_enc, x_dec, y = train_ds.get_batch()
            logits, loss = model(x_enc, x_dec, y)
        else:
            x, y = train_ds.get_batch()
            logits, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            train_cfg.get("grad_clip_norm", 1.0),
        )
        optimizer.step()

        if step % train_cfg["eval_interval"] == 0 or step == train_cfg["max_iters"] - 1:
            model.eval()
            eval_iters = train_cfg.get("eval_iters", 100)
            with torch.no_grad():
                val_losses = torch.zeros(eval_iters)
                for k in range(eval_iters):
                    if is_seq2seq:
                        vx_enc, vx_dec, vy = val_ds.get_batch()
                        _, vloss = model(vx_enc, vx_dec, vy)
                    else:
                        vx, vy = val_ds.get_batch()
                        _, vloss = model(vx, vy)
                    val_losses[k] = vloss.item()
                val_loss = val_losses.mean().item()
            model.train()

            wandb.log(
                {
                    "step": step,
                    "train/loss": loss.item(),
                    "val/loss": val_loss,
                    "train/learning_rate": lr,
                }
            )

            print(
                f"Step {step:05d} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f} | LR: {lr:.2e}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                ckpt_path = os.path.join(checkpoint_dir, f"{selected_exp['id']}_best.pt")
                torch.save(
                    {
                        "step": step,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss": best_val_loss,
                        "config": selected_exp,
                    },
                    ckpt_path,
                )
                print(f"   [+] Saved record snapshot: {ckpt_path}")
            else:
                patience_counter += 1
                if patience_counter >= train_cfg["early_stopping_patience"]:
                    print(f"Early stopping triggered at step {step}.")
                    break

    wandb.finish()
    print(f"Training run completed. Best Validation Loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()