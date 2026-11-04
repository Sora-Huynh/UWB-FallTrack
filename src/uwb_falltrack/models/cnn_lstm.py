# Input: (B, 6, T, 88). Output: (B, T) frame-level scores before sigmoid.
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class ResidualDilatedConv1d(nn.Module):
    """Mask-aware dilated 1D temporal residual block with pre-LayerNorm and GELU."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        if dilation < 1:
            raise ValueError("dilation must be a positive integer")
        padding = dilation * (kernel_size // 2)
        self.norm1 = nn.LayerNorm(channels)
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation, bias=False
        )
        self.norm2 = nn.LayerNorm(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, frame_valid: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C), frame_valid: (B, T) bool
        mask = frame_valid.unsqueeze(-1)
        h = self.norm1(x).masked_fill(~mask, 0.0)
        h = F.gelu(h)
        h = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h = h.masked_fill(~mask, 0.0)
        h = self.norm2(h).masked_fill(~mask, 0.0)
        h = self.dropout(F.gelu(h))
        h = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        return (x + self.dropout(h)).masked_fill(~mask, 0.0)


class FallCNNBiLSTM(nn.Module):
    """Multi-scale Residual 1D-CNN + Packed BiLSTM with dual-path fusion for frame-level fall detection."""

    def __init__(
        self,
        window_frames: int = 1280,
        cnn_channels: int = 96,
        kernel_size: int = 5,
        conv_dilations: Sequence[int] = (1, 2, 4),
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        if window_frames < 1 or cnn_channels < 1 or lstm_hidden < 1 or lstm_layers < 1:
            raise ValueError("Model dimensions and layer counts must be positive")
        if not conv_dilations:
            raise ValueError("conv_dilations must be nonempty")

        self.window_frames = int(window_frames)
        self.cnn_channels = int(cnn_channels)
        self.lstm_hidden = int(lstm_hidden)
        self.lstm_layers = int(lstm_layers)

        # 1. Spatial range-channel projection stem: (6 * 88 = 528) -> cnn_channels
        self.stem_proj = nn.Linear(6 * 88, self.cnn_channels)
        self.stem_norm = nn.LayerNorm(self.cnn_channels)
        self.stem_dropout = nn.Dropout(dropout)

        # 2. Multi-scale dilated temporal CNN blocks
        self.conv_blocks = nn.ModuleList(
            [
                ResidualDilatedConv1d(
                    channels=self.cnn_channels,
                    kernel_size=kernel_size,
                    dilation=int(d),
                    dropout=dropout,
                )
                for d in conv_dilations
            ]
        )

        # 3. Bidirectional LSTM for long-range temporal context
        self.lstm_norm = nn.LayerNorm(self.cnn_channels)
        self.lstm = nn.LSTM(
            input_size=self.cnn_channels,
            hidden_size=self.lstm_hidden,
            num_layers=self.lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if self.lstm_layers > 1 else 0.0,
        )

        # 4. Dual-path fusion (local CNN features + global BiLSTM context) & frame classifier head
        fused_dim = self.cnn_channels + 2 * self.lstm_hidden
        self.head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, self.cnn_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.cnn_channels, 1),
        )

    def forward(self, x: torch.Tensor, valid_lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:] != (6, self.window_frames, 88):
            raise ValueError(f"Expected (B,6,{self.window_frames},88), got {tuple(x.shape)}")
        batch = x.shape[0]
        if valid_lengths is None:
            valid_lengths = torch.full((batch,), self.window_frames, device=x.device, dtype=torch.int64)
        valid_lengths = valid_lengths.to(device=x.device, dtype=torch.int64)
        if valid_lengths.shape != (batch,) or ((valid_lengths < 1) | (valid_lengths > self.window_frames)).any():
            raise ValueError("Invalid actual frame lengths")

        frame_valid = torch.arange(self.window_frames, device=x.device)[None, :] < valid_lengths[:, None]
        mask = frame_valid.unsqueeze(-1)

        # Mask padded frames using actual stream length
        x = x.masked_fill(~frame_valid[:, None, :, None], 0.0)

        # Spatial stem: (B, 6, T, 88) -> (B, T, 528) -> (B, T, C)
        frames = x.permute(0, 2, 1, 3).reshape(batch, self.window_frames, 6 * 88)
        h_cnn = self.stem_proj(frames).masked_fill(~mask, 0.0)
        h_cnn = self.stem_dropout(F.gelu(self.stem_norm(h_cnn).masked_fill(~mask, 0.0)))

        # Multi-scale temporal CNN backbone
        for block in self.conv_blocks:
            h_cnn = block(h_cnn, frame_valid)

        # Packed Bidirectional LSTM over valid sequence lengths
        lstm_in = self.lstm_norm(h_cnn).masked_fill(~mask, 0.0)
        if lstm_in.is_cuda:
            self.lstm.flatten_parameters()
        packed = pack_padded_sequence(
            lstm_in, valid_lengths.to(device="cpu", dtype=torch.int64), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        h_lstm, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=self.window_frames)
        h_lstm = h_lstm.masked_fill(~mask, 0.0)

        # Dual-path fusion & frame logits
        fused = torch.cat([h_cnn, h_lstm], dim=-1)
        logits = self.head(fused).squeeze(-1)
        return logits.masked_fill(~frame_valid, 0.0)


def masked_bce(logits: torch.Tensor, labels: torch.Tensor, pos_weight: float | torch.Tensor) -> torch.Tensor:
    # Skip labels marked -1 when computing loss.
    valid = labels >= 0
    if not valid.any():
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(
        logits[valid].float(),
        labels[valid].float(),
        pos_weight=torch.as_tensor(pos_weight, device=logits.device, dtype=torch.float32),
    )
