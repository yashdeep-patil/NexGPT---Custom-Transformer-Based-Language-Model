# Mini GPT configuration for our custom small GPT model
# This trains a character-level GPT on Shakespeare with a small model

out_dir = 'out-mini-gpt'
eval_interval = 100
eval_iters = 100
log_interval = 10

always_save_checkpoint = False

wandb_log = False
wandb_project = 'mini-gpt'
wandb_run_name = 'mini-gpt-char'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

# Mini GPT model (~3.23M parameters including position embeddings)
n_layer = 4
n_head = 4
n_embd = 256
dropout = 0.1

learning_rate = 3e-4
max_iters = 2000
lr_decay_iters = 2000
min_lr = 3e-5
beta2 = 0.9

warmup_iters = 100

device = 'cpu'
compile = False
