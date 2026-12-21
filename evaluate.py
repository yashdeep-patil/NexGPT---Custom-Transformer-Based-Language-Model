"""Evaluate a saved GPT checkpoint on deterministic validation batches."""

import argparse
import json
import math
import os
import pickle

import numpy as np
import torch

from model import GPT, GPTConfig


def load_checkpoint_model(checkpoint_path, device):
    """Load a checkpoint, including checkpoints saved from torch.compile."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_args = checkpoint["model_args"]
    config = model_args if isinstance(model_args, GPTConfig) else GPTConfig(**model_args)
    model = GPT(config)
    prefix = "_orig_mod."
    state_dict = {
        key[len(prefix):] if key.startswith(prefix) else key: value
        for key, value in checkpoint["model"].items()
    }
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return checkpoint, model, config


def json_value(value):
    """Convert scalar tensors saved by older checkpoints to JSON values."""
    return value.item() if isinstance(value, torch.Tensor) and value.numel() == 1 else value


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="out-mini-gpt/ckpt.pt")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--report", default="evaluation_report.json")
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if args.batches < 1 or args.batch_size < 1:
        raise ValueError("--batches and --batch-size must both be positive")

    checkpoint, model, config = load_checkpoint_model(args.checkpoint, args.device)
    dataset = checkpoint.get("config", {}).get("dataset", "shakespeare_char")
    data_dir = os.path.join("data", dataset)
    val_path = os.path.join(data_dir, "val.bin")
    meta_path = os.path.join(data_dir, "meta.pkl")
    if not os.path.exists(val_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(f"Expected validation data and metadata in {data_dir}")

    with open(meta_path, "rb") as file:
        meta = pickle.load(file)
    if meta["vocab_size"] != config.vocab_size:
        raise ValueError("Dataset vocabulary does not match model vocabulary")
    val_data = np.memmap(val_path, dtype=np.uint16, mode="r")
    if len(val_data) <= config.block_size:
        raise ValueError("Validation dataset is too small for this model context length")

    rng = np.random.default_rng(args.seed)
    weighted_loss = 0.0
    total_targets = 0
    batch_losses = []
    print(f"Evaluating {args.checkpoint} on {args.device} ({args.batches} batches)...")
    with torch.inference_mode():
        for _ in range(args.batches):
            starts = rng.integers(0, len(val_data) - config.block_size, size=args.batch_size)
            x = np.stack([val_data[start:start + config.block_size] for start in starts]).astype(np.int64)
            y = np.stack([val_data[start + 1:start + config.block_size + 1] for start in starts]).astype(np.int64)
            _, loss = model(torch.from_numpy(x).to(args.device), torch.from_numpy(y).to(args.device))
            batch_loss = loss.item()
            batch_losses.append(batch_loss)
            weighted_loss += batch_loss * y.size
            total_targets += y.size

    validation_loss = weighted_loss / total_targets
    report = {
        "checkpoint": args.checkpoint,
        "checkpoint_iteration": json_value(checkpoint.get("iter_num")),
        "checkpoint_best_validation_loss": json_value(checkpoint.get("best_val_loss")),
        "dataset": dataset,
        "model": vars(config),
        "evaluation": {
            "validation_loss": validation_loss,
            "character_level_perplexity": math.exp(validation_loss),
            "batch_loss_standard_deviation": float(np.std(batch_losses, ddof=1)) if len(batch_losses) > 1 else 0.0,
            "batches": args.batches,
            "batch_size": args.batch_size,
            "sequence_length": config.block_size,
            "sampled_target_characters": total_targets,
            "seed": args.seed,
            "device": args.device,
        },
    }
    with open(args.report, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(f"Validation loss: {validation_loss:.4f}")
    print(f"Character-level perplexity: {math.exp(validation_loss):.4f}")
    print(f"Wrote report: {args.report}")


if __name__ == "__main__":
    main()
