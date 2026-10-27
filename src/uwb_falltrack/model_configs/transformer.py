# Transformer settings.
CONFIG = {
    "architecture": {"patch_size": 8, "d_model": 64, "n_heads": 4,
                     "n_layers": 2, "ff_dim": 128, "dropout": 0.1},
    "epochs": 20,
    "patience": 5,
    "batch_size": 8,
    "learning_rate": 0.0003,
    "weight_decay": 0.01,
    "max_pos_weight": 20.0,
    "grad_clip": 1.0,
    "thresholds": [i / 100 for i in range(5, 100, 5)],
}
