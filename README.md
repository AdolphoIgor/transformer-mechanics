# transformer-mechanics: Foundational Transformer Architectures & Tensor Mechanics

Empirical investigation and architectural benchmark suite for training Transformer models from scratch under critical data constraints (~1MB TinyShakespeare corpus).

## Overview & Empirical Highlights

This repository implements, regularizes, and evaluates fundamental attention-based architectures in pure PyTorch:
* **Capacity Paradox Mitigation**: Resolving representational sparsity and severe overfitting on limited corpora.
* **Tokenization Paradigms**: Byte-Level BPE (BBPE) with constrained vocabulary (512 tokens) vs Character-level lookup.
* **Structural Regularization**: Symmetric Weight Tying across embeddings and LM heads to reduce parameter volume by ~50%.
* **Activation Dynamics**: Gaussian Error Linear Units (GELU) to stabilize residual error flow over standard ReLU.
* **Numerical Stabilization**: Normal weight initialization ($\mu=0.0, \sigma=0.02$) paired with Cosine Annealing and Linear Warmup.

---

## Architectural Benchmark Matrix

| Model | Paradigm | Attention Type | Tokenizer | Weight Tying | Activation | Params | Best Val Loss | Tracking |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bigram-Baseline** | Lookup | None | Char (65) | No | None | ~4.2K | 2.6585 | [W&B Run](https://wandb.ai) |
| **MiniGPT-Char** | Decoder | Causal Self-Attn | Char (65) | No | ReLU | ~0.85M | 2.1400 | [W&B Run](https://wandb.ai) |
| **MiniGPT-BBPE** | Decoder | Causal Self-Attn | BBPE (512) | Shared (Emb $\leftrightarrow$ Head) | GELU | ~0.78M | 2.7543 | [W&B Run](https://wandb.ai) |
| **MiniBERT-MLM** | Encoder | Bidirectional | Char + [MASK] | Shared | GELU | ~0.65M | 0.2583 | [W&B Run](https://wandb.ai) |
| **MiniT5-Seq2Seq** | Enc-Dec | Cross-Attention | BBPE (512) | Triad (Enc/Dec/Head) | GELU | ~1.15M | 1.6820 | [W&B Run](https://wandb.ai) |

---

## Repository Architecture

```text
transformer-mechanics/
├── configs/            # Declarative experiment parameters (YAML)
├── src/
│   ├── tokenizers/     # Base, CharTokenizer, and BBPETokenizer
│   ├── models/
│   │   ├── layers/     # AttentionHead, MultiHeadAttention, Blocks, Embeddings
│   │   ├── architectures/ # Bigram, MiniGPT, MiniBERT, MiniT5
│   │   └── factory.py  # Model instantiation factory
│   ├── data/           # Causal, Masked (MLM), and Seq2Seq loaders
│   ├── engine/         # Schedulers, Inference (Temperature/Top-K), Trainer
│   └── train.py        # Central CLI entrypoint
├── notebooks/          # Headless GPU execution runners
└── checkpoints/        # Persisted best snapshots only

transformer-mechanics/
├── configs/
│   ├── dataset/
│   │   ├── tinyshakespeare.yaml          # Ingestão de texto bruto (1MB)
│   │   └── synthetic_reversal.yaml       # Inversão de strings sintéticas (MiniT5 Char)
│   ├── tokenizer/
│   │   ├── bbpe_512.yaml                 # Byte-Level BPE (Vocab 512, special tokens)
│   │   └── char_level.yaml               # Alfabeto char-level (65 chars + MASK)
│   ├── model/
│   │   ├── bigram.yaml                   # Baseline linear
│   │   ├── minigpt_char.yaml             # Ablação 1: Decoder Char + ReLU
│   │   ├── minigpt_bbpe.yaml             # Ablação 2: Decoder BBPE + GELU + Weight Tying
│   │   ├── minibert_mlm.yaml             # Ablação 3: Encoder Bidirecional + 15% MASK
│   │   └── minit5_seq2seq.yaml           # Ablação 4: Seq2Seq com Cross-Attention
│   └── train_default.yaml                # Cosine Warmup, Early Stopping, W&B
│
├── src/
│   ├── tokenizers/
│   │   ├── base.py                       # Interface abstrata (encode, decode, vocab_size)
│   │   ├── char_tokenizer.py             # Extraído de stoi/itos (Notebooks 01, 03, 05, 06)
│   │   └── bbpe.py                       # Extraído do ByteLevelBPETokenizer (Notebooks 02, 04)
│   │
│   ├── models/
│   │   ├── layers/
│   │   │   ├── attention.py              # Unificação de Head e MultiHeadAttention
│   │   │   ├── feedforward.py            # Unificação do FeedForward (GELU vs ReLU)
│   │   │   └── embeddings.py             # Positional + Shared Token Embedding Table
│   │   ├── architectures/
│   │   │   ├── bigram.py                 # Extraído de SimpleLanguageModel (Notebook 05)
│   │   │   ├── minigpt.py                # Extraído de LanguageModel (Notebooks 02, 06)
│   │   │   ├── minibert.py               # Extraído de BERTModel (Notebook 03)
│   │   │   └── minit5.py                 # Extraído de MiniT5 (Notebooks 01, 04)
│   │   └── factory.py                    # Builder dinâmico acoplado às configs YAML
│   │
│   ├── data/
│   │   ├── causal_dataset.py             # Extraído de get_batch Causal (Notebooks 02, 06)
│   │   ├── masked_dataset.py             # Extraído de get_batch MLM com 15% mask (Notebook 03)
│   │   └── seq2seq_dataset.py            # Extraído de data_pairs e padding (Notebooks 01, 04)
│   │
│   ├── engine/
│   │   ├── scheduler.py                  # Extraído de get_lr Cosine + Warmup (Notebooks 01, 02)
│   │   ├── inference.py                  # Extraído de generate com Temp 0.7 e restore_sentence
│   │   └── trainer.py                    # Loop desacoplado com W&B e Best Checkpoint logic
│   └── train.py                          # CLI Runner universal
```

## Quickstart

### 1. Installation

```bash
git clone [https://github.com/AdolphoIgor/transformer-mechanics.git](https://github.com/AdolphoIgor/transformer-mechanics.git)
cd transformer-mechanics
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

```

### 2. Running an Ablation Experiment

```bash
# MiniGPT with Byte-Level BPE, GELU, and Weight Tying
PYTHONPATH=. python src/train.py \
  --model_type minigpt \
  --tokenizer_type bbpe \
  --vocab_size 512 \
  --activation GELU \
  --weight_tying \
  --temperature 0.7

# MiniT5 Sequence-to-Sequence with Cross-Attention
PYTHONPATH=. python src/train.py \
  --model_type minit5 \
  --tokenizer_type bbpe \
  --vocab_size 512 \
  --activation GELU \
  --weight_tying

```