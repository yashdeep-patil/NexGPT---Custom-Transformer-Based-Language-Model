# Mini GPT - A Small GPT Language Model

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.14%2B-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A character-level GPT language model implementation built from scratch in pure PyTorch. This project demonstrates the fundamental architecture of GPT models for text generation.

## Overview

This is a simplified, educational implementation of GPT-2 architecture focused on learning and experimentation. The model operates at character level, mapping each unique character in the training text to an integer token.

## Architecture

- **Type**: Decoder-only Transformer (GPT-style)
- **Level**: Character-level tokenization
- **Parameter Count**: ~3.5M (configurable)

### Default Mini GPT Configuration
| Parameter | Value |
|-----------|-------|
| Layers (n_layer) | 4 |
| Attention Heads (n_head) | 4 |
| Embedding Dim (n_embd) | 256 |
| Context Size (block_size) | 256 characters |
| Dropout | 0.1 |

## Project Structure

```
GPT/
├── model.py              # GPT model architecture
├── train.py              # Training loop with DDP support
├── sample.py             # Text generation from trained models
├── bench.py              # Model benchmarking
├── configurator.py       # Command-line config overrides
├── config/               # Training configurations
│   ├── train_mini_gpt.py # Our mini GPT config
│   ├── train_shakespeare_char.py # Reference config
│   └── finetune_shakespeare.py   # Finetuning config
├── data/                 # Training datasets
│   └── shakespeare_char/  # Character-level Shakespeare
└── out/                  # Training outputs
```

## Installation

```bash
pip install torch numpy tqdm transformers datasets tiktoken wandb
```

## Quick Start (CPU)

Train on Shakespeare with the mini GPT configuration:

```bash
# Prepare data (if not already done)
python data/shakespeare_char/prepare.py

# Train the model
python train.py config/train_mini_gpt.py --device=cpu --compile=False

# Sample from the trained model
python sample.py --out_dir=out-mini-gpt --device=cpu
```

## Training on GPU

```bash
python train.py config/train_mini_gpt.py
```

## Configuration

Training configurations can be overridden via command line:

```bash
python train.py config/train_mini_gpt.py --batch_size=128 --n_embd=512 --max_iters=5000
```

### Key Parameters

| Parameter | Description |
|-----------|-------------|
| `n_layer` | Number of transformer blocks |
| `n_head` | Number of attention heads |
| `n_embd` | Embedding dimension |
| `block_size` | Context length |
| `batch_size` | Training batch size |
| `max_iters` | Maximum training iterations |
| `learning_rate` | Peak learning rate |
| `dropout` | Dropout probability |

## Model Checkpointing

Checkpoints are saved to `out-mini-gpt/ckpt.pt` containing:
- Model weights
- Optimizer state
- Training iteration
- Best validation loss

## Generation

```bash
# Generate from trained checkpoint
python sample.py --out_dir=out-mini-gpt --num_samples=5 --max_new_tokens=200

# Generate from GPT-2 pretrained
python sample.py --init_from=gpt2 --start="The meaning of life is"
```

## Requirements

- Python 3.10+
- PyTorch 2.0+
- NumPy, tqdm

Optional:
- wandb (for experiment tracking)
- transformers, datasets, tiktoken (for GPT-2 checkpoints and datasets)

## Learning Resources

This implementation is heavily inspired by Andrej Karpathy's nanoGPT:
- [nanoGPT GitHub](https://github.com/karpathy/nanoGPT)
- [Zero to Hero: GPT](https://karpathy.ai/zero-to-hero.html)

## Acknowledgment

This project builds on the excellent work at [nanoGPT](https://github.com/karpathy/nanoGPT).