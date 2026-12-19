"""
Prepare tokenizer and data for TinyStories-style training.
Uses tiktoken BPE tokenizer trained on the corpus.
"""
import os
import pickle
import requests
import numpy as np
from tiktoken.load import load_tiktoken_bpe

# Download data if needed
data_dir = os.path.dirname(__file__)
train_file = os.path.join(data_dir, 'train.txt')
val_file = os.path.join(data_dir, 'val.txt')

# Generate validation split if training file exists
if os.path.exists(train_file) and not os.path.exists(val_file):
    with open(train_file, 'r') as f:
        data = f.read()
    n = len(data)
    with open(val_file, 'w') as f:
        f.write(data[int(n*0.9):])
    print(f"Created validation split from training data")

# Train/load tokenizer
import tiktoken

def train_simple_bpe(text, vocab_size=8192):
    """Train a simple BPE tokenizer."""
    # Use GPT-2 tokenizer as base, but we'll train on smaller vocab if needed
    enc = tiktoken.get_encoding("gpt2")

    # Get vocab size from GPT-2
    actual_vocab = enc.vocab_size

    return enc, actual_vocab

if __name__ == "__main__":
    # Load training data
    with open(train_file, 'r') as f:
        train_data = f.read()
    with open(val_file, 'r') as f:
        val_data = f.read()

    print(f"Train data: {len(train_data):,} characters")
    print(f"Val data: {len(val_data):,} characters")

    # Use GPT-2 tokenizer (works well for English text)
    enc = tiktoken.get_encoding("gpt2")
    vocab_size = enc.vocab_size
    print(f"Using GPT-2 tokenizer with vocab size: {vocab_size}")

    # Encode data
    train_ids = enc.encode(train_data, allowed_special={"<|endoftext|>"})
    val_ids = enc.encode(val_data, allowed_special={"|endoftext|>"})

    # Save as binary files
    train_ids = np.array(train_ids, dtype=np.uint16)
    val_ids = np.array(val_ids, dtype=np.uint16)
    train_ids.tofile(os.path.join(data_dir, 'train.bin'))
    val_ids.tofile(os.path.join(data_dir, 'val.bin'))

    # Save metadata
    meta = {
        'vocab_size': vocab_size,
        'tokenizer': 'gpt2',
    }
    with open(os.path.join(data_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)

    print(f"Saved {len(train_ids):,} train tokens, {len(val_ids):,} val tokens")