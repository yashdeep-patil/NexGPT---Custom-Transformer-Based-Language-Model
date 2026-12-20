import os
import pickle
import math
import numpy as np
import torch
from model import GPTConfig, GPT
# --------------------------------------------------
# Evaluation settings
# --------------------------------------------------
CHECKPOINT_PATH = "out-mini-gpt/ckpt.pt"
BATCH_SIZE = 64
EVAL_BATCHES = 200
RANDOM_SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# --------------------------------------------------
# Reproducibility
# --------------------------------------------------
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# --------------------------------------------------
# Load checkpoint
# --------------------------------------------------
if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)
model_args = checkpoint["model_args"]
# model_args may be a GPTConfig object or a dict; handle both
if hasattr(model_args, 'n_layer'):
    # It's a GPTConfig object - use directly
    config = model_args
else:
    # It's a dict - create GPTConfig from it
    config = GPTConfig(**model_args)
checkpoint_config = checkpoint.get("config", {})
dataset = checkpoint_config.get("dataset", "shakespeare_char")
print("=" * 55)
print("NEXGPT MODEL EVALUATION")
print("=" * 55)
print(f"Device: {DEVICE}")
print(f"Checkpoint: {CHECKPOINT_PATH}")
print(f"Training iteration: {checkpoint.get('iter_num', 'Unknown')}")
print(
    "Recorded checkpoint validation loss:",
    checkpoint.get("best_val_loss", "Unavailable")
)
print(f"Dataset: {dataset}")
# --------------------------------------------------
# Reconstruct model
# --------------------------------------------------
model = GPT(config)
model.load_state_dict(checkpoint["model"])
model.to(DEVICE)
model.eval()
total_parameters = sum(
    parameter.numel() for parameter in model.parameters()
)
print(f"Total parameters: {total_parameters:,}")
print(f"Layers: {config.n_layer}")
print(f"Heads: {config.n_head}")
print(f"Embedding dimension: {config.n_embd}")
print(f"Block size: {config.block_size}")
print(f"Vocabulary size: {config.vocab_size}")
# --------------------------------------------------
# Load validation dataset
# --------------------------------------------------
data_dir = os.path.join("data", dataset)
val_path = os.path.join(data_dir, "val.bin")
meta_path = os.path.join(data_dir, "meta.pkl")
if not os.path.exists(val_path):
    raise FileNotFoundError(f"Validation data not found: {val_path}")
if not os.path.exists(meta_path):
    raise FileNotFoundError(f"Dataset metadata not found: {meta_path}")
with open(meta_path, "rb") as file:
    meta = pickle.load(file)
val_data = np.memmap(
    val_path,
    dtype=np.uint16,
    mode="r"
)
block_size = config.block_size
if len(val_data) <= block_size:
    raise ValueError("Validation dataset is too small.")
if meta["vocab_size"] != config.vocab_size:
    raise ValueError("Dataset vocabulary does not match model vocabulary.")
# --------------------------------------------------
# Deterministic validation sampling
# --------------------------------------------------
rng = np.random.default_rng(RANDOM_SEED)
total_loss = 0.0
total_targets = 0
batch_losses = []
print("\nEvaluating validation data...")
with torch.inference_mode():
    for batch_index in range(EVAL_BATCHES):
        starts = rng.integers(
            0,
            len(val_data) - block_size,
            size=BATCH_SIZE
        )
        x = np.stack([
            val_data[start:start + block_size].astype(np.int64)
            for start in starts
        ])
        y = np.stack([
            val_data[start + 1:start + block_size + 1].astype(np.int64)
            for start in starts
        ])
        x = torch.from_numpy(x).to(DEVICE)
        y = torch.from_numpy(y).to(DEVICE)
        _, loss = model(x, y)
        batch_loss = loss.item()
        batch_losses.append(batch_loss)
        target_count = y.numel()
        total_loss += batch_loss * target_count
        total_targets += target_count
# --------------------------------------------------
# Calculate metrics
# --------------------------------------------------
validation_loss = total_loss / total_targets
perplexity = math.exp(validation_loss)
loss_std = float(np.std(batch_losses, ddof=1))
loss_standard_error = loss_std / math.sqrt(EVAL_BATCHES)
# --------------------------------------------------
# Final report
# --------------------------------------------------
print("\n" + "=" * 55)
print("EVALUATION RESULTS")
print("=" * 55)
print(f"Validation loss: {validation_loss:.4f}")
print(f"Character-level perplexity: {perplexity:.4f}")
print(f"Batch loss standard deviation: {loss_std:.4f}")
print(f"Loss standard error: {loss_standard_error:.4f}")
print(f"\nEvaluation batches: {EVAL_BATCHES}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Sequence length: {block_size}")
print(f"Sampled target characters: {total_targets:,}")
print("\nEvaluation completed successfully.")
print("=" * 55)
