"""CPU smoke test for model construction, forward passes, and checkpoint loading."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from evaluate import load_checkpoint_model
from model import GPT, GPTConfig


def main():
    config = GPTConfig(block_size=8, vocab_size=16, n_layer=1, n_head=1, n_embd=16)
    model = GPT(config)
    tokens = torch.randint(config.vocab_size, (2, config.block_size))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, config.block_size, config.vocab_size)
    assert torch.isfinite(loss)

    checkpoint_path = os.environ.get("CHECKPOINT_PATH", "out-mini-gpt/ckpt.pt")
    if os.path.exists(checkpoint_path):
        _, checkpoint_model, checkpoint_config = load_checkpoint_model(checkpoint_path, "cpu")
        with torch.inference_mode():
            checkpoint_model(torch.zeros((1, min(8, checkpoint_config.block_size)), dtype=torch.long))
        print(f"Checkpoint load passed: {checkpoint_path}")
    else:
        print("Model forward pass passed; checkpoint test skipped (no checkpoint found).")


if __name__ == "__main__":
    main()
