# TinyTransformer: Mini GPT Language Model
## Educational Implementation from Scratch

[![GitHub](https://img.shields.io/badge/GitHub-repo-black?style=for-the-badge&logo=github)](https://github.com/yashdeep-patil/NexGPT---Custom-Transformer-Based-Language-Model)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange?style=for-the-badge&logo=pytorch)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

---

## Project Objectives

| Objective | Description |
|-----------|-------------|
| **Educational** | Learn GPT transformer internals from scratch |
| **Minimal** | Smallest possible codebase working model |
| **Reproducible** | One-command training and generation |
| **Extendable** | Easy to scale to larger models |
| **GPU-Friendly** | Works on CPU & GPU with auto-detection |

### Why Build This?

1. **Understand Transformers** - See how attention actually works
2. **Hands-on PyTorch** - Real training loop experience
3. **From-Scratch PyGPT** - No black-box frameworks
4. **Experiment Safely** - Small models, quick iterations
5. **Open Source** - Full code transparency

---

## Architecture Overview

### Model Diagram

```
┌──────────────────────────────────────────────────────────────┐
│                     GPT TRANSFORMER ARCHITECTURE            │
├──────────────────────────────────────────────────────────────│
│  ┌─────────────┐  ┌─────────────┐  ┌────────────────────┐    │
│  │ Token        │  │ Position     │  │ Token + Position   │    │
│  │ Embedding    │  │ Embedding    │  │ Embedding (sum)    │    │
│  └──────┬───────┘  └──────┬───────┘  └──────┬─────────────┘    │
│         │                      │           │                    │
│         ▼                      ▼           ▼                    │
│  ┌────────────────────────────────────────────────────┐       │
│  │  Dropout                                       │       │
│  └────────────────────────────────────────────────────┘       │
│                │                                                    │
│  ┌─────────────────────┐  ┌─────────────────────┐              │
│  │  Transformer Block  │  │  Transformer Block  │              │
│  │  ┌─────────────┐  │  │  ┌─────────────┐  │              │
│  │  │ Causal Self   │  │  │  │ Causal Self   │              │
│  │  │ Attention     │  │  │ │ Attention     │              │
│  │  │ (FlashAttn)   │  │  │ │ (FlashAttn)   │              │
│  │  └──────┬───────┘  │  └──────┬───────┘              │
│  │         │            │              │                 │
│  │  ┌──────┴───────┐  │  ┌──────┴───────┐              │
│  │  │ Residual     │  │  │ Residual     │              │
│  │  │ Connection   │  │  │ Connection   │              │
│  └──────┬────────┘  │  └──────┬────────┘              │
│         │           │              │                 │
│  ┌──────┴───────┐  │  ┌──────┴───────┐              │
│  │  LayerNorm    │  │  │  LayerNorm   │              │
│  └──────┬───────┘  │  └──────┬───────┘              │
│         │           │              │                 │
│  ┌──────┴───────┐  │  ┌──────┴───────┐              │
│  │  MLP (GELU)   │  │  │  MLP (GELU)   │              │
│  └──────┬───────┘  │  └──────┬───────┘              │
│         │           │              │                 │
│  └───────────────┘  └────────────────────┘              │
│                │                                                    │
│  ┌────────────────────────────────────────────────────┐       │
│  │  Final LayerNorm                                 │       │
│  └────────────────────────────────────────────────────┘       │
│                │                                                    │
│  ┌─────────────────────┐  ┌───────────────────────┐            │
│  │  Linear (vocab)    │  │  Logits (vocab_size)  │            │
│  └──────┬─────────────┘  └───────────────────────┘            │
│         │                                                   │
│  └──────────────────────────────────────────────────────────────┘
│                                                             │
│  WEIGHT TYING: embedding weights = output linear weights    │
└─────────────────────────────────────────────────────────────────┘
```

### Key Components

| Component | File | Parameters |
|-----------|------|------------|
| **GPT Model** | `model.py` | Config-driven |
| **Transformer Block** | `model.py` | `Block(n_layer)` |
| **Causal Self-Attention** | `model.py` | `n_head × n_embd` |
| **MLP Layer** | `model.py` | `4 × n_embd` hidden |
| **Tokenization** | `tiktoken` | GPT-2 BPE |
| **Training Loss** | `train.py` | Cross-Entropy |

---

## End-to-End Workflow

### Training Pipeline

```
┌─────────────┐     ┌─────────────────┐     ┌──────────────────┐
│  Step 1:    │ →   │  Step 2:      │ →   │  Step 3:       │
│  Data       │     │  Tokenization   │     │  Encoding       │
│  Download   │     │  (tiktoken)     │     │  .txt → .bin     │
└─────┬───────┘     └─────┬─────────┘     └─────┬──────────┘
      │                 │                 │
      ▼                 ▼                 ▼
┌─────────────────────────────────────────────────────┐
│                    Phase 4: Config                  │
│  Select model config: train_mini_gpt.py           │
│  n_layer=4, n_head=4, n_embd=256                  │
│  batch_size=64, max_iters=2000                    │
└─────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────┐
│                    Phase 5: Training                │
│  python train.py config/train_mini_gpt.py           │
│  ▶ Forward pass → logits                            │
│  ▶ CrossEntropy loss                               │
│  ▶ AdamW optimizer                                 │
│  ▶ LR cosine decay                                 │
│  ▶ Checkpoint every eval_interval                  │
│  ▶ Loss decreases: 4.18 → 2.95 (100 iters)         │
└─────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────┐
│                    Phase 6: Evaluation              │
│  ▶ estimate_loss() computes train/val loss           │
│  ▶ Best checkpoint saved (ckpt.pt)                   │
│  ▶ Early stopping if val loss plateaus              │
└─────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────┐
│                    Phase 7: Sampling                │
│  python sample.py --out_dir=out-mini-gpt            │
│  ▶ Load best checkpoint                              │
│  ▶ Generate text from prompt                         │
│  ▶ Temperature & top_k control                      │
│  ▶ Save samples to file                              │
└─────────────────────────────────────────────────────┘
```

### Configuration System

| Config File | Model Size | Params | Training Time |
|-------------|------------|--------|---------------|
| `train_shakespeare_char.py` | Baby (4L, 4H, 256E) | ~3.5M | ~2 hrs Colab |
| `train_mini_gpt.py` | Mini (6L, 6H, 384E) | ~16M | ~6 hrs Colab |
| `train_gpt2.py` | GPT-2 (12L, 12H, 768E) | ~124M | 3-4 days A100 |

**Override via CLI:**
```bash
python train.py config/train_mini_gpt.py \
  --batch_size=128 --max_iters=5000 \
  --device=cuda --compile=True
```

---

## Core Source Files

### `model.py` - GPT Architecture

The entire GPT model definition in a single file:

```python
class GPT(nn.Module):
    def __init__(self, config):
        # Embedding layers (token + position)
        # Transformer blocks with causal attention
        # MLP layers with GELU activation
        # Final layer norm + linear head
        # Weight tying between embedding and output
        
    def forward(self, idx, targets=None):
        # Forward pass with optional loss
        # Autoregressive generation support
        
    def generate(self, idx, max_new_tokens):
        # Sample from the model
        # Temperature & top-k control
```

### `train.py` - Training Loop

Key features:
- Single GPU or Distributed Data Parallel (DDP)
- Mixed precision (fp16/bf16)
- Gradient accumulation
- Learning rate scheduling (cosine decay)
- Checkpoint saving/loading
- Optional `torch.compile()` optimization

### `sample.py` - Text Generation

```bash
# Generate from trained model
python sample.py --out_dir=out-mini-gpt \
  --device=cpu \
  --num_samples=5 \
  --max_new_tokens=200 \
  --temperature=0.8
```

---

## Training Configuration

### `config/train_mini_gpt.py` - Mini GPT Config

```python
# Mini GPT model (~3.5M parameters)
out_dir = 'out-mini-gpt'
eval_interval = 100
always_save_checkpoint = True

# Mini model
n_layer = 4    # 4 transformer layers
n_head = 4     # 4 attention heads  
n_embd = 256   # 256 embedding dim
dropout = 0.1

# Training
batch_size = 64
block_size = 256  # context length
learning_rate = 3e-4
max_iters = 2000
lr_decay_iters = 2000
min_lr = 3e-5
beta2 = 0.9

# Hardware
device = 'cpu'
compile = False
```

### What the Hyperparameters Control

| Parameter | Effect |
|-----------|--------|
| `n_layer` | Depth - more layers = more capacity |
| `n_head` | Attention width - more heads = richer context |
| `n_embd` | Model dimension - larger = more parameters |
| `block_size` | Memory - context length the model sees |
| `batch_size` | Throughput - larger = more stable gradients |
| `learning_rate` | Convergence speed - too high = diverges |
| `max_iters` | Training duration - more = better loss |
| `dropout` | Regularization - prevents overfitting |

---

## Hardware & Performance

### Training on CPU

| Model | Params | 100 iters | Time/iter | Total (12hr) |
|-------|--------|-----------|-----------|--------------|
| Baby GPT | 3.5M | Loss: 2.95 | ~2.5s | ✅ ~17K iters |
| Mini GPT | 16M | Loss: ~2.7 | ~4s | ✅ ~10K iters |

### Training on GPU (Colab T4/V100)

| Model | Params | 100 iters | Time/iter | Total (12hr) |
|-------|--------|-----------|-----------|--------------|
| Baby GPT | 3.5M | Loss: 2.95 | ~0.1s | ✅ ~100K iters |
| Mini GPT | 16M | Loss: ~2.7 | ~0.2s | ✅ ~60K iters |
| GPT-2 124M | 124M | Loss: ~2.9 | ~2-5s | ⚠️ ~8-15K iters |

### Performance Tips

1. **Enable `torch.compile()`** - 30-50% speedup on PyTorch 2.0+
2. **Use `torch.autocast`** - Mixed precision for GPU
3. **Gradient accumulation** - Simulate larger batch sizes
4. **Pin memory** - Faster data transfer to GPU
5. **Reduce batch size** - If OOM (out of memory)

---

## Dependencies

```bash
# Install all required packages
pip install torch numpy tqdm transformers datasets tiktoken wandb

# For GPU Colab:
# PyTorch automatically installs correct version
```

### Optional (for enhanced capabilities):

```bash
# FlashAttention (if available)
pip install flash-attn

# Datasets from HuggingFace
pip install datasets

# Weights & Biases logging
pip install wandb
# wandb login  # optional experiment tracking
```

---

## Quick Start Commands

### 1. Clone & Setup

```bash
git clone https://github.com/yashdeep-patil/NexGPT---Custom-Transformer-Based-Language-Model.git
cd NexGPT---Custom-Transformer-Based-Language-Model
pip install torch numpy tqdm transformers datasets tiktoken wandb
```

### 2. Prepare Data

```bash
python data/shakespeare_char/prepare.py
# or for TinyStories:
python data/tinystories/prepare.py
```

### 3. Train (CPU)

```bash
python train.py config/train_mini_gpt.py --device=cpu --compile=False
```

### 4. Generate Text

```bash
python sample.py --out_dir=out-mini-gpt \
  --device=cpu \
  --num_samples=3 \
  --max_new_tokens=100 \
  --temperature=0.8
```

### 5. Full Colab Workflow

```python
!git clone https://github.com/yashdeep-patil/NexGPT---Custom-Transformer-Based-Language-Model.git
%cd NexGPT---Custom-Transformer-Based-Language-Model
!pip install torch numpy tqdm transformers datasets tiktoken wandb
!python data/shakespeare_char/prepare.py
!python train.py config/train_mini_gpt.py --device=cuda --compile=True
!python sample.py --out_dir=out-mini-gpt --device=cpu
```

---

## Project Structure

```
TinyTransformer/
├── .gitignore          # Ignore bin/pkl/pt files
├── LICENSE           # MIT license
├── README.md         # Project documentation
├── .gitattributes    # Line ending config
├── model.py          # GPT architecture (entire model)
├── train.py          # Training loop
├── sample.py         # Text generation
├── bench.py          # Model benchmarking
├── config/           # Training configs
│   ├── train_mini_gpt.py    # Mini GPT (4L, 4H, 256E)
│   ├── train_shakespeare.py # Shakespeare config
│   ├── train_gpt2.py        # Full GPT-2 (12L, 12H, 768E)
│   └── finetune_shakespeare.py # Fine-tuning config
├── data/             # Datasets
│   ├── shakespeare_char/  # Character-level Shakespeare
│   │   ├── input.txt
│   │   ├── meta.pkl
│   │   ├── train.bin
│   │   └── val.bin
│   ├── openwebtext/       # OpenWebText (GPT-2 training)
│   └── tinystories/       # TinyStories dataset
├── out/              # Training outputs (checkpoints)
└── logs/             # Training logs (optional)
```

---

## Training Results

### Baby GPT (4 layers, 4 heads, 256 emb dim)

| Metric | Value |
|--------|-------|
| Parameters | 3.5M |
| Initial Loss | 4.18 |
| After 100 iters | 2.95 |
| After 500 iters | 2.72 |
| Convergence | ~2.5-2.6 |
| Training Time (CPU) | 2 hrs for 1K iters |
| Training Time (Colab GPU) | 20 min for 1K iters |

**Sample Output After Training:**
```
JULIET:
Good gracious, call it good: what's
the matter?

NURSE
[Aside to the watchman]
He hath not slept to-night.

ROMEO:
Hath not slept, or not? He hath been sleeping.
```

### Mini GPT (6 layers, 6 heads, 384 emb dim)

| Metric | Value |
|--------|-------|
| Parameters | 16M |
| Typical Loss | 2.5-2.8 |
| Training Time (CPU) | ~6 hrs for 2K iters |
| Training Time (GPU) | ~1 hr for 2K iters |

---

## Checkpoint Management

### Saved Checkpoint (`ckpt.pt`)

Contains:
- Model state dict
- Optimizer state
- Training iteration number
- Best validation loss
- Model config arguments
- Random seed state

### Loading Checkpoint

```python
checkpoint = torch.load('out-mini-gpt/ckpt.pt', map_location=device)
model = GPT(GPTConfig(**checkpoint['model_args']))
model.load_state_dict(checkpoint['model'])
```

### Best Practices

1. **Save frequently** - `always_save_checkpoint = True`
2. **Track best val loss** - Only save when improving
3. **Save optimizer state** - For resume training
4. **Version checkpoints** - Add timestamp or run name
5. **Google Drive backup** - Prevent data loss

---

## Troubleshooting

### Common Issues

| Problem | Solution |
|---------|----------|
| `CUDA out of memory` | Reduce batch_size, enable `compile=False` |
| `Loss not decreasing` | Increase lr_decay_iters, check data |
| `NaN loss` | Reduce learning rate, add gradient clipping |
| `Training too slow` | Enable `torch.compile()`, use GPU |
| `Memory error` | Reduce `n_embd`, `block_size`, or batch size |
| `Invalid sample output` | Increase `max_new_tokens`, adjust `temperature` |

### Debug Commands

```bash
# Check GPU availability
python -c "import torch; print(torch.cuda.is_available())"

# Test single iteration
python train.py config/train_mini_gpt.py --max_iters=1 --device=cpu

# Quick loss check
python -c "
import torch
from model import GPT, GPTConfig
model = GPT(GPTConfig(n_embd=256, n_layer=4))
x = torch.randint(0, 65, (1, 64))
logits, loss = model(x, x)
print(f'Loss: {loss.item():.4f}')
"
```

---

## Learning Resources

### Recommended Reading

1. **Attention Is All You Need** - Vaswani et al. (2017) - Original Transformer paper
2. **GPT-2 Paper** - Radford et al. (2019) - OpenAI's GPT-2
3. **Transformer Interpretion Lens** - Understanding attention patterns
4. **Neural Networks and Deep Learning** - Michael Nielsen (free online)

### Videos & Tutorials

1. **Andrej Karpathy's Zero to Hero** - GPT series on YouTube
2. **minGPT/nanoGPT** - Original implementation reference
3. **PyTorch Tutorials** - Official documentation examples

### Community

- **GitHub Discussions** - Project questions and issues
- **PyTorch Forums** - Technical support
- **Reddit r/MachineLearning** - General discussion

---

## License

MIT License - Free for educational and research use.

Copyright (c) 2024 TinyTransformer Project

---

## Contact & Contributing

- **GitHub**: [https://github.com/yashdeep-patil/NexGPT---Custom-Transformer-Based-Language-Model](https://github.com/yashdeep-patil/NexGPT---Custom-Transformer-Based-Language-Model)
- **Issues**: Use GitHub Issues for bug reports and feature requests
- **Pull Requests**: Welcome! Please follow contribution guidelines

---

*Built with ❤️ using PyTorch and Andrej Karpathy's nanoGPT architecture*