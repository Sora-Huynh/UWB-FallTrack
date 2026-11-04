# CNN-BiLSTM settings (standalone frame-level model + RTX 4060 GPU training config).
CONFIG = {
    "architecture": {
        "cnn_channels": 96,
        "kernel_size": 5,
        "conv_dilations": [1, 2, 4],
        "lstm_hidden": 64,
        "lstm_layers": 2,
        "dropout": 0.15,
    },
    "epochs": 20,
    "patience": 5,
    "batch_size": 16,
    "learning_rate": 0.0005,
    "weight_decay": 0.01,
    "max_pos_weight": 20.0,
    "grad_clip": 1.0,
    "thresholds": [i / 100 for i in range(5, 100, 5)],
}
