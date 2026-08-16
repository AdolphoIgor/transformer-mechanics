import argparse
import os
import requests
import torch
from src.data.causal_dataset import CausalDataset
from src.data.masked_dataset import MaskedDataset
from src.data.seq2seq_dataset import Seq2SeqDataset
from src.engine.inference import generate_autoregressive, generate_seq2seq
from src.engine.scheduler import CosineWarmupScheduler
from src.models.architectures.bigram import BigramLanguageModel
from src.models.architectures.minibert import MiniBERT
from src.models.architectures.minigpt import MiniGPT
from src.models.architectures.minit5 import MiniT5
from src.tokenization.bbpe import BBPETokenizer
from src.tokenization.char_tokenizer import CharacterTokenizer
import wandb


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_type",
        type=str,
        default="minigpt",
        choices=["bigram", "minigpt", "minibert", "minit5"],
    )
    parser.add_argument(
        "--tokenizer_type",
        type=str,
        default="bbpe",
        choices=["char", "bbpe"],
    )
    parser.add_argument("--vocab_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--block_size", type=int, default=256)
    parser.add_argument("--n_embd", type=int, default=128)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--activation", type=str, default="GELU", choices=["GELU", "ReLU"]
    )
    parser.add_argument("--weight_tying", action="store_true", default=True)
    parser.add_argument("--max_iters", type=int, default=5000)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--early_stopping_patience", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--min_lr", type=float, default=5e-5)
    parser.add_argument("--warmup_iters", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.7)
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Ingestão de Dados
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    text = requests.get(url).text

    # Tokenização
    if args.tokenizer_type == "char":
        tokenizer = CharacterTokenizer(
            text, special_tokens=["[MASK]", "<pad>", "<s>", "</s>"]
        )
        encoded_data = tokenizer.encode(text)
    else:
        tokenizer = BBPETokenizer(vocab_size=args.vocab_size)
        tokenizer.train_from_corpus([text])
        encoded_data = tokenizer.encode(text)

    vocab_size = tokenizer.get_vocab_size()
    split_idx = int(0.9 * len(encoded_data))

    # Construção do Modelo
    if args.model_type == "bigram":
        model = BigramLanguageModel(vocab_size).to(device)
    elif args.model_type == "minigpt":
        model = MiniGPT(
            vocab_size=vocab_size,
            n_embd=args.n_embd,
            n_head=args.n_head,
            n_layer=args.n_layer,
            block_size=args.block_size,
            dropout=args.dropout,
            activation=args.activation,
            weight_tying=args.weight_tying,
        ).to(device)
    elif args.model_type == "minibert":
        model = MiniBERT(
            vocab_size=vocab_size,
            n_embd=args.n_embd,
            n_head=args.n_head,
            n_layer=args.n_layer,
            block_size=args.block_size,
            dropout=args.dropout,
            activation=args.activation,
            weight_tying=args.weight_tying,
        ).to(device)
    elif args.model_type == "minit5":
        model = MiniT5(
            vocab_size=vocab_size,
            n_embd=args.n_embd,
            n_head=args.n_head,
            n_layer=args.n_layer,
            block_size=args.block_size,
            dropout=args.dropout,
            activation=args.activation,
            weight_tying=args.weight_tying,
        ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=0.1
    )
    scheduler = CosineWarmupScheduler(
        args.learning_rate, args.min_lr, args.warmup_iters, args.max_iters
    )

    # Datasets
    if args.model_type in ["bigram", "minigpt"]:
        train_ds = CausalDataset(
            encoded_data[:split_idx], args.block_size, args.batch_size, device
        )
        val_ds = CausalDataset(
            encoded_data[split_idx:], args.block_size, args.batch_size, device
        )
    elif args.model_type == "minibert":
        mask_id = (
            tokenizer.stoi.get("[MASK]")
            if args.tokenizer_type == "char"
            else tokenizer.token_to_id("<mask>")
        )
        train_ds = MaskedDataset(
            encoded_data[:split_idx],
            args.block_size,
            args.batch_size,
            mask_id,
            device,
        )
        val_ds = MaskedDataset(
            encoded_data[split_idx:],
            args.block_size,
            args.batch_size,
            mask_id,
            device,
        )
    elif args.model_type == "minit5":
        lines = [
            tokenizer.encode(line.strip())
            for line in text.split("\n")
            if len(line.strip()) > 0
        ]
        pairs = [
            (lines[i], lines[i + 1])
            for i in range(len(lines) - 1)
            if len(lines[i]) > 0 and len(lines[i + 1]) > 0
        ]
        n_pairs = int(0.9 * len(pairs))
        pad_id = (
            tokenizer.stoi.get("<pad>")
            if args.tokenizer_type == "char"
            else tokenizer.token_to_id("<pad>")
        )
        sos_id = (
            tokenizer.stoi.get("<s>")
            if args.tokenizer_type == "char"
            else tokenizer.token_to_id("<s>")
        )
        train_ds = Seq2SeqDataset(
            pairs[:n_pairs],
            args.block_size,
            args.batch_size,
            pad_id,
            sos_id,
            device,
        )
        val_ds = Seq2SeqDataset(
            pairs[n_pairs:],
            args.block_size,
            args.batch_size,
            pad_id,
            sos_id,
            device,
        )

    # Inicialização W&B
    wandb.init(
        project="transformer-mechanics",
        name=f"{args.model_type}_{args.tokenizer_type}_vocab{vocab_size}",
        config=vars(args),
    )

    best_val_loss = float("inf")
    patience_counter = 0
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Loop de Treinamento
    for step in range(args.max_iters):
        lr = scheduler.get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if args.model_type == "minit5":
            x_enc, x_dec, y = train_ds.get_batch()
            logits, loss = model(x_enc, x_dec, y)
        else:
            x, y = train_ds.get_batch()
            logits, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % args.eval_interval == 0 or step == args.max_iters - 1:
            model.eval()
            with torch.no_grad():
                val_losses = torch.zeros(100)
                for k in range(100):
                    if args.model_type == "minit5":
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
                    "lr": lr,
                }
            )

            print(
                f"Passo {step:05d} | Train: {loss.item():.4f} | Val: {val_loss:.4f} | LR: {lr:.2e}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(
                    model.state_dict(),
                    os.path.join(checkpoint_dir, f"{args.model_type}_best.pt"),
                )
            else:
                patience_counter += 1
                if patience_counter >= args.early_stopping_patience:
                    print(f"Early stopping acionado no passo {step}.")
                    break

    wandb.finish()


if __name__ == "__main__":
    main()