# ADR 0001: Decoupled Experiment Registry and Dual Execution Modes

* **Status:** Accepted
* **Date:** 2026-08-28
* **Deciders:** Neural-Mechanics Architecture Team

## Context
Training runs previously relied on brittle CLI argument chaining or hardcoded corpus acquisition directly inside execution scripts. This tight coupling introduced three primary bottlenecks:
1. Data sources and tokenization strategies were non-reusable across distinct model architectures without script modification.
2. Experiment parameters lacked a single, version-controlled source of truth, impeding exact reproduction.
3. Automated compute runners (e.g., Google Colab, Kaggle, CI pipelines) required manual parameter passing, while local developer workflows lacked an interactive selection interface.

## Decision
1. **Master Experiment Registry:** Consolidate all dataset paths, task definitions (causal, masked, seq2seq), tokenizer hyperparameters, model topologies, and training settings into a declarative master registry (`configs/experiments.json`).
2. **Unified Data Provider:** Implement `DataManager` (`src/data/loader.py`) to decouple data ingestion from model execution. The provider abstracts remote HTTP acquisition with local caching, local file loading, and dynamic synthetic generation.
3. **Dual-Mode Orchestration:** Re-architect `src/train.py` to support two complementary execution modes:
   * **Interactive Mode (Default):** Prompts a terminal selection menu displaying available experiment presets when executed without arguments.
   * **Headless Mode (`--experiment <id>`):** Executes a targeted experiment configuration deterministically for CI/CD and cloud runners.

## Consequences
* **Positive:**
  * Establishes 100% parameter reproducibility across environments.
  * Extends support to new corpora and fine-tuning tasks purely via JSON declarations with zero modifications to engine code.
  * Eliminates redundant downloading via disk-backed caching.
* **Negative:**
  * Adding custom ablation runs requires strict JSON schema compliance in `configs/experiments.json`.
  * Introduces an additional data abstraction layer (`DataManager`) between raw text and PyTorch dataset tensors.