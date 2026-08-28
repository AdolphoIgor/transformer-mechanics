# Neural-Mechanics: Foundational Transformer Architectures & Tensor Mechanics

An empirical research suite and benchmarking framework for training, regularizing, and evaluating foundational attention-based neural architectures from scratch in pure PyTorch.

---

## Architectural Benchmarks & Empirical Matrix

The repository evaluates structural solutions to the **Capacity Paradox**—the tendency of autoregressive attention models to overfit and exhibit severe representational sparsity when exposed to critical data scarcity (~1MB raw text).

| Experiment ID | Architecture | Paradigm | Attention Mechanism | Tokenizer | Weight Tying | Activation | Baseline Val Loss |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `bigram_baseline_shakespeare` | Bigram | Lookup | None (Direct Projection) | Character (65) | None | None | 2.6585 |
| `minigpt_bbpe_shakespeare` | MiniGPT | Causal LM | Causal Multi-Head Attention | Byte-Level BPE (512) | Shared (Embedding $\leftrightarrow$ LM Head) | GELU | 2.7543 |
| `minit5_seq2seq_shakespeare` | MiniT5 | Seq2Seq | Bidirectional Enc + Causal/Cross Dec | Byte-Level BPE (512) | Triad (Enc/Dec/Head) | GELU | 1.6820 |
| `minibert_mlm_shakespeare` | MiniBERT | Masked LM | Bidirectional Attention | Char + `[MASK]` | Shared (Embedding $\leftrightarrow$ LM Head) | GELU | 0.2583 |
| `minit5_synthetic_reversal` | MiniT5 | Seq2Seq | Bidirectional Enc + Causal/Cross Dec | Character (28) | None | ReLU | 0.0012 |

---

## Key Technical Implementations

* **Decoupled Configuration Ecosystem:** All dataset endpoints, tokenizer parameters, layer dimensions, and training hyperparameters are isolated in declarative registries (`configs/experiments.json`), ensuring zero hardcoded values in execution scripts.
* **Tokenization Optimization:** Custom Byte-Level Byte Pair Encoding (BBPE) with vocabulary compression (512 tokens) to internalize syntactic delimiters and prevent orthographic fragmentation.
* **Structural Regularization:** Exact tensor coupling (Weight Tying) between input embedding tables and output linear projection heads, reducing total trainable parameters by up to 50%.
* **Gradient Stabilization:** Gaussian Error Linear Units (GELU) paired with Cosine Annealing with Linear Warmup to mitigate dead neuron saturation and numerical drift.
* **Snapshot Governance:** Strict Early Stopping logic monitoring validation loss with zero disk bloat (only historical best checkpoints are persisted).

---

## Repository Structure

```text
Neural-Mechanics/
├── configs/
│   └── experiments.json          # Master experiment registry and parameter presets
├── src/
│   ├── data/
│   │   ├── loader.py             # Data fetching, local caching, and dataset factory
│   │   ├── causal_dataset.py     # Autoregressive sequence batcher
│   │   ├── masked_dataset.py     # Stochastic 15% MLM batch generator
│   │   └── seq2seq_dataset.py    # Teacher-forcing Seq2Seq batch generator
│   ├── engine/
│   │   ├── inference.py          # Temperature-scaled autoregressive & Seq2Seq generation
│   │   ├── scheduler.py          # Cosine Annealing with Linear Warmup
│   │   └── trainer.py            # Headless training engine with W&B logging
│   ├── models/
│   │   ├── architectures/        # Bigram, MiniGPT, MiniBERT, and MiniT5
│   │   ├── layers/               # AttentionHead, MultiHeadAttention, Blocks, Embeddings
│   │   └── factory.py            # Dynamic model builder
│   ├── tokenization/
│   │   ├── base.py               # Abstract Tokenizer interface
│   │   ├── bbpe.py               # Byte-Level BPE trainer and wrapper
│   │   └── char_tokenizer.py     # Character-level tokenizer
│   └── train.py                  # Interactive CLI selector & orchestrator
├── notebooks/
│   └── run_colab.ipynb           # Headless compute engine driver for cloud GPUs
├── checkpoints/                  # Persisted best model snapshots (git-ignored)
└── requirements.txt              # Core dependencies