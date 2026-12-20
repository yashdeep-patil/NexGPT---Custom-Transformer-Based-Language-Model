
# NexGPT — Custom Transformer-Based Language Model

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

NexGPT is an educational, character-level GPT-style language model implemented in PyTorch. It explores decoder-only Transformer architecture through model construction, training, checkpoint management, autoregressive text generation, and language-model evaluation.

The implementation is based on the educational approach and code structure of [nanoGPT](https://github.com/karpathy/nanoGPT). It is a compact learning project, not a production LLM or a general-purpose chatbot.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Model Architecture](#model-architecture)
- [Dataset and Tokenization](#dataset-and-tokenization)
- [Training](#training)
- [Experiment Results](#experiment-results)
- [Text Generation](#text-generation)
- [Evaluation](#evaluation)
- [Installation](#installation)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Limitations](#limitations)
- [Acknowledgments](#acknowledgments)
- [License](#license)

## Project Overview

NexGPT is a small decoder-only Transformer trained to predict the next character in Shakespeare's text. The project demonstrates the main stages of a language-modeling workflow:

- Character-level text preprocessing and vocabulary construction.
- Token and positional embeddings.
- Multi-head causal self-attention.
- Transformer blocks with feed-forward layers.
- Residual connections, layer normalization, and dropout.
- Training with cross-entropy loss and AdamW.
- Checkpoint saving and resuming.
- Autoregressive text generation with temperature and top-k sampling.
- Validation loss and character-level perplexity evaluation.

## Model Architecture

The model uses a decoder-only GPT-style Transformer.

### Configuration

| Component | Value |
|---|---:|
| Architecture | Decoder-only Transformer |
| Total parameters | 3,230,208 (~3.23M) |
| Transformer layers | 4 |
| Attention heads | 4 |
| Embedding dimension | 256 |
| Context length | 256 characters |
| Vocabulary size | 65 |
| Dropout | 0.1 |
| Tokenization | Character-level |

The total parameter count includes positional embeddings. The model's displayed parameter count in the training script is lower because its parameter-count helper excludes positional embeddings by default.

### Main Components

1. **Token and positional embeddings:** Map character IDs and sequence positions to learned vector representations.
2. **Causal multi-head self-attention:** Allows each position to attend to preceding and current positions, not future characters.
3. **Transformer blocks:** Combine attention, feed-forward layers, GELU activation, normalization, dropout, and residual connections.
4. **Language-model head:** Produces logits over the character vocabulary for next-character prediction.
5. **Weight tying:** Shares the token-embedding weights with the output projection.
6. **Autoregressive generation:** Repeatedly predicts and samples the next character.

### Architecture Diagram

![NexGPT model architecture](project_architecture.svg)

The broader training workflow is shown in [workflow_diagram.svg](workflow_diagram.svg).

## Dataset and Tokenization

The primary experiment uses the Tiny Shakespeare character-level dataset. The preprocessing script is `data/shakespeare_char/prepare.py`.

The script obtains the source text when it is not already present, builds character-to-integer mappings, and creates training and validation data.

### Dataset Statistics

| Property | Value |
|---|---:|
| Total characters | 1,115,394 |
| Training characters | 1,003,854 |
| Validation characters | 111,540 |
| Vocabulary size | 65 |
| Training split | 90% |
| Validation split | 10% |

### Generated Files

| File | Purpose |
|---|---|
| `input.txt` | Source Shakespeare text |
| `train.bin` | Encoded training data |
| `val.bin` | Encoded validation data |
| `meta.pkl` | Vocabulary and encoding metadata |

These files are generated locally and excluded from Git tracking. Run the preprocessing script to recreate them.

NexGPT uses character-level tokenization, not BPE or another subword tokenizer.

## Training

The training loop is implemented in `train.py`. The primary experiment configuration is `config/train_mini_gpt.py`.

### Training Settings

| Parameter | Value |
|---|---:|
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Minimum learning rate | 0.00003 |
| Batch size | 64 |
| Block size | 256 |
| Gradient accumulation steps | 1 |
| Warmup iterations | 100 |
| Default maximum iterations | 2,000 |
| Learning-rate decay iterations | 2,000 |
| Evaluation interval | 100 |
| Evaluation batches per estimate | 100 |

The training implementation includes cross-entropy loss, AdamW optimization, learning-rate warmup and cosine decay, gradient clipping, periodic train/validation loss estimation, and checkpoint saving. The code also includes optional mixed-precision execution, compilation, and Distributed Data Parallel support.

### Checkpointing

The configured output directory is `out-mini-gpt/`; the checkpoint filename is `ckpt.pt`.

A checkpoint stores model weights, optimizer state, model arguments, training iteration, best validation loss, and configuration information. The training script supports resuming from a checkpoint with `--init_from=resume`.

**The trained checkpoint is not tracked in Git.** A fresh clone does not contain the historical trained model.

## Experiment Results

A training experiment was completed in Google Colab using an NVIDIA Tesla T4 GPU. The run resumed from an earlier checkpoint and continued to iteration 4,000; it was not a fresh 4,000-iteration run.

### Experiment Configuration

| Property | Result |
|---|---|
| Dataset | Shakespeare character-level |
| Training device | NVIDIA Tesla T4 |
| Final iteration | 4,000 |
| Batch size | 64 |
| Context length | 256 |
| Total model parameters | 3,230,208 |
| Optimizer | AdamW |

### Final Training Log

At iteration 4,000, the training output reported:

| Metric | Value |
|---|---:|
| Training loss | 1.3670 |
| Validation loss | 1.5823 |

The run retained the configuration's `lr_decay_iters=2000` setting while continuing training to iteration 4,000. Therefore, the learning-rate decay schedule did not span the full 4,000 iterations.

### Independent Evaluation

A separate evaluation was performed using the saved checkpoint and sampled validation sequences.

| Metric | Result |
|---|---:|
| Validation loss | 1.5850 |
| Character-level perplexity | 4.8792 |
| Evaluation batches | 200 |
| Batch size | 64 |
| Sequence length | 256 |
| Sampled target characters | 3,276,800 |
| Random seed | 42 |
| Evaluation device | CUDA |

The independent evaluation uses randomly sampled validation windows, so its validation loss is not expected to be identical to the training-time validation estimate.

Perplexity here is calculated at the character level. It should not be directly compared with perplexity reported for subword-token language models.

Detailed results are recorded in [evaluation_report.json](evaluation_report.json). That JSON file was manually populated from the verified evaluation output; it is not automatically generated by `evaluate.py`.

## Text Generation

The generation script is `sample.py`. It supports autoregressive sampling with configurable temperature, top-k filtering, sample count, and maximum generated-token count.

Example command:

```bash
python sample.py \
    --out_dir=out-mini-gpt \
    --device=cpu \
    --num_samples=2 \
    --max_new_tokens=200 \
    --temperature=0.8 \
    --top_k=40 \
    --compile=False
```

Use `--device=cuda` when a compatible CUDA GPU is available. The checkpoint and generated dataset metadata must be present.

The model generates Shakespeare-like character and dialogue patterns, but output can include grammatical errors, repetition, and incoherent passages. This is expected for a small character-level model trained on a limited corpus.

## Evaluation

The evaluation script is `evaluate.py`. It reconstructs the model, restores the saved checkpoint weights, and evaluates the model on sampled validation sequences.

Run:

```bash
python evaluate.py
```

The evaluation reports checkpoint and model configuration details, validation loss, character-level perplexity, batch-loss standard deviation, and loss standard error.

The evaluation implementation must load the trained weights after constructing the model:

```python
model = GPT(config)
model.load_state_dict(checkpoint["model"])
model.to(DEVICE)
model.eval()
```

Without loading the checkpoint state, evaluation would measure a randomly initialized model rather than the trained model.

## Installation

### Requirements

- Python 3.10 or later.
- PyTorch 2.0 or later.
- NumPy.
- Requests.
- tiktoken.

Install the core dependencies:

```bash
pip install torch numpy requests tiktoken
```

Optional dependencies may be needed for additional repository workflows, such as Weights & Biases experiment tracking or loading pretrained GPT-2 weights.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/yashdeep-patil/NexGPT---Custom-Transformer-Based-Language-Model.git
cd NexGPT---Custom-Transformer-Based-Language-Model
```

### 2. Install dependencies

```bash
pip install torch numpy requests tiktoken
```

### 3. Prepare the dataset

```bash
python data/shakespeare_char/prepare.py
```

This generates the encoded training and validation files and character-vocabulary metadata.

### 4. Train from scratch

For CPU:

```bash
python train.py config/train_mini_gpt.py \
    --init_from=scratch \
    --device=cpu \
    --compile=False
```

For a CUDA GPU:

```bash
python train.py config/train_mini_gpt.py \
    --init_from=scratch \
    --device=cuda \
    --compile=False
```

To train a new model for 4,000 iterations:

```bash
python train.py config/train_mini_gpt.py \
    --init_from=scratch \
    --max_iters=4000 \
    --device=cuda \
    --compile=False
```

The configuration's default `lr_decay_iters` remains 2,000 unless overridden. To make the decay schedule span 4,000 iterations, also pass `--lr_decay_iters=4000`.

These commands start new training runs. They do not reproduce the historical checkpoint or its exact training trajectory.

### 5. Resume from a checkpoint

If a compatible checkpoint is available in the configured output directory:

```bash
python train.py config/train_mini_gpt.py \
    --init_from=resume \
    --max_iters=4000 \
    --device=cuda \
    --compile=False
```

The checkpoint must exist before using resume mode.

### 6. Generate text

After training and saving a checkpoint, run the generation command from the [Text Generation](#text-generation) section.

### 7. Evaluate the model

With the checkpoint and prepared validation data available:

```bash
python evaluate.py
```

## Repository Structure

```text
NexGPT/
├── config/
│   ├── eval_gpt2.py
│   ├── eval_gpt2_medium.py
│   ├── eval_gpt2_large.py
│   ├── eval_gpt2_xl.py
│   ├── finetune_shakespeare.py
│   ├── train_gpt2.py
│   ├── train_mini_gpt.py
│   └── train_shakespeare_char.py
├── data/
│   ├── openwebtext/
│   │   ├── prepare.py
│   │   └── readme.md
│   ├── shakespeare/
│   │   ├── prepare.py
│   │   └── readme.md
│   ├── shakespeare_char/
│   │   ├── prepare.py
│   │   └── readme.md
│   └── tinystories/
│       ├── prepare.py
│       └── train.txt
├── model.py
├── train.py
├── sample.py
├── evaluate.py
├── bench.py
├── configurator.py
├── nexGPT.ipynb
├── evaluation_report.json
├── project_architecture.svg
├── workflow_diagram.svg
├── generate_pdf.py
├── TinyTransformer_End_to_End_Workflow.pdf
├── PROJECT_SUMMARY.md
├── README.md
├── LICENSE
├── .gitignore
└── .gitattributes
```

### Main Files

| File | Description |
|---|---|
| `model.py` | GPT model architecture and Transformer components |
| `train.py` | Training loop, optimization, and checkpoint management |
| `sample.py` | Autoregressive text generation |
| `evaluate.py` | Checkpoint-based validation evaluation |
| `bench.py` | Model benchmarking |
| `configurator.py` | Command-line configuration overrides |
| `config/train_mini_gpt.py` | Primary mini-GPT training configuration |
| `data/shakespeare_char/prepare.py` | Shakespeare character-level preprocessing |
| `nexGPT.ipynb` | Google Colab experiment notebook |
| `evaluation_report.json` | Recorded evaluation results |
| `project_architecture.svg` | Model architecture diagram |
| `workflow_diagram.svg` | Training workflow diagram |
| `generate_pdf.py` | PDF generation script |
| `PROJECT_SUMMARY.md` | Additional project documentation |

The repository also contains reference configurations and preparation scripts for other datasets and GPT-2 model variants. Those are not the configuration used for the reported NexGPT mini-GPT experiment.

Generated dataset binaries, metadata, and model checkpoints are excluded from Git tracking.

## Limitations

- Character-level tokenization is less compact than modern subword tokenization.
- The vocabulary contains only 65 characters.
- The model has approximately 3.23 million parameters.
- Training data is limited to Shakespeare's text.
- Generated text is not consistently coherent.
- The model is not instruction-tuned.
- No retrieval-augmented generation (RAG) pipeline is implemented.
- No production inference API or deployment system is included.

NexGPT is intended for educational experimentation and understanding language-model internals, not production deployment or general-purpose conversation.

## Acknowledgments

This project is inspired by [Andrej Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT), an accessible implementation of GPT-style language models in PyTorch.

Additional learning resources:

- [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html)
- [PyTorch Documentation](https://pytorch.org/docs/)

NexGPT is an independent educational adaptation and acknowledges nanoGPT as an architectural and implementation reference.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
