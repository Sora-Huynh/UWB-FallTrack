# Input: (B, 6, T, 88). Output: (B, T) scores before sigmoid.
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class FallTransformer(nn.Module):
    def __init__(self, window_frames=1280, patch_size=8, d_model=64, n_heads=4,
                 n_layers=2, ff_dim=128, dropout=0.1):
        super().__init__()
        if window_frames % patch_size or d_model % n_heads:
            raise ValueError("Window/patch and embedding/head dimensions must divide exactly")
        self.window_frames = window_frames
        self.patch_size = patch_size
        self.projection = nn.Linear(patch_size * 6 * 88, d_model)
        self.position = nn.Parameter(torch.empty(1, window_frames // patch_size, d_model))
        nn.init.normal_(self.position, std=0.02)
        self.dropout = nn.Dropout(dropout)
        # Create each layer with separate weights.
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
                dim_feedforward=ff_dim, dropout=dropout, activation="gelu",
                batch_first=True, norm_first=True)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, patch_size)

    def forward(self, x, valid_lengths=None):
        if x.ndim != 4 or x.shape[1:] != (6, self.window_frames, 88):
            raise ValueError(f"Expected (B,6,{self.window_frames},88), got {tuple(x.shape)}")
        batch = x.shape[0]
        if valid_lengths is None:
            valid_lengths = torch.full((batch,), self.window_frames, device=x.device)
        valid_lengths = valid_lengths.to(x.device)
        if valid_lengths.shape != (batch,) or ((valid_lengths < 1) | (valid_lengths > self.window_frames)).any():
            raise ValueError("Invalid actual frame lengths")
        frame_valid = torch.arange(self.window_frames, device=x.device)[None] < valid_lengths[:, None]
        # Mask padded frames using the actual stream length.
        x = x.masked_fill(~frame_valid[:, None, :, None], 0)
        tokens = x.permute(0, 2, 1, 3).reshape(batch, self.window_frames // self.patch_size, -1)
        token_padding = ~frame_valid.reshape(batch, -1, self.patch_size).any(dim=-1)
        h = self.dropout(self.projection(tokens) + self.position)
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=token_padding)
        logits = self.head(self.norm(h)).reshape(batch, self.window_frames)
        return logits.masked_fill(~frame_valid, 0)


def masked_bce(logits, labels, pos_weight):
    # Skip labels marked -1 when computing loss.
    valid = labels >= 0
    if not valid.any():
        return logits.sum() * 0
    return F.binary_cross_entropy_with_logits(
        logits[valid].float(), labels[valid].float(),
        pos_weight=torch.as_tensor(pos_weight, device=logits.device, dtype=torch.float32))
