# Shared configuration for train.py and infer.py

bpe_path        = "sflow.bpe"
dict_path       = "../bbq-tool/full.bin"
checkpoint_path = "model.pt"

# Model dimensions
d_word     = 128
d_state    = 64
num_layers = 3

# Special tokens (must match steno-tok / main.rs)
BOST         = 281   # Beginning of stroke — end-of-output signal during inference
EOST         = 282   # End of stroke — start-of-output signal
IGNORE_IDX   = -1
TOK_BPE_BASE = 302   # First BPE merge token (must match main.rs)

# Training hyperparameters
context_len         = 256
sequences_per_epoch = 10_000
learning_rate       = 1e-3
num_epochs          = 10
batch_size          = 8
