"""Layer 2 of the three-layer detector: a hybrid CNN-BiLSTM that verifies each candidate fall.

Layer 1 (LightGBM, low threshold) proposes candidate intervals. Layer 2 looks at ``WINDOW_S``
seconds of per-frame curves centred on the candidate and outputs the probability that it is a real
(evaluated) fall. Layer 3 (``boundary_model``) then moves the edges of the candidates kept.

Input channels, at ``RATE`` Hz (the 50 Hz frames are averaged in pairs):
- for each of the 6 cached channels (frame difference and EMA, 3 radars): mean over range bins,
  max over range bins, share of bins above ``ACTIVE_Z`` (18 channels; no absolute range position);
- log motion energy of the difference and EMA channels (2);
- the layer-1 fall probability (1);
- a mask that is 1 inside the candidate interval (1);
- optionally more per-frame curves appended to ``StreamInput.curves`` (e.g. posture change), after
  the 20 above; the number of channels then follows ``curves``.
Channels are standardised with statistics of the training streams.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from uwb_falltrack.io import RATE_HZ

WINDOW_S = 10.0
DOWN = 2                                   # 50 Hz -> 25 Hz
RATE = RATE_HZ // DOWN
WIN = int(WINDOW_S * RATE)                 # 250 steps
ACTIVE_Z = 1.0
N_CH = 22


def stream_curves(raw: np.ndarray, stats: dict, e_diff: np.ndarray, e_ema: np.ndarray, chunk: int = 8192) -> np.ndarray:
    """``(20, T)`` float32 curves of one stream from the raw cache ``(6, T, 88)`` and two energy series."""
    n = raw.shape[1]
    mean, std = stats["mean"][:, None, None], stats["std"][:, None, None]
    out = np.empty((20, n), dtype=np.float32)
    for a in range(0, n, chunk):
        x = (np.asarray(raw[:, a:a + chunk], dtype=np.float32) - mean) / std
        out[0:6, a:a + chunk] = x.mean(axis=2)
        out[6:12, a:a + chunk] = x.max(axis=2)
        out[12:18, a:a + chunk] = (x > ACTIVE_Z).mean(axis=2)
    out[18], out[19] = e_diff, e_ema
    return out


@dataclass
class StreamInput:
    curves: np.ndarray        # (20 + extra, T) at 50 Hz
    prob: np.ndarray          # (T,) layer-1 probability at 50 Hz

    @property
    def n(self) -> int:
        return self.prob.shape[0]

    @property
    def n_channels(self) -> int:
        return self.curves.shape[0] + 2


def window(inp: StreamInput, start_s: float, end_s: float, shift_s: float = 0.0) -> np.ndarray:
    """``(n_channels, WIN)`` input for one candidate; the window is centred on the candidate (+ ``shift_s``)."""
    c = (start_s + end_s) / 2 + shift_s
    t = c - WINDOW_S / 2 + (np.arange(WIN * DOWN)) / RATE_HZ
    idx = np.clip(np.round(t * RATE_HZ).astype(int), 0, inp.n - 1)
    c = inp.curves.shape[0]
    x = np.empty((c + 2, WIN * DOWN), dtype=np.float32)
    x[:c] = inp.curves[:, idx]
    x[c] = inp.prob[idx]
    x[c + 1] = ((t >= start_s) & (t < end_s)).astype(np.float32)
    return x.reshape(c + 2, WIN, DOWN).mean(axis=2)


class CNN(nn.Module):
    """Hybrid CNN-BiLSTM verifier with dual mean+max temporal pooling for Layer 2."""
    def __init__(self, n_ch: int = N_CH, cnn_filters: tuple[int, int] = (48, 64), lstm_hidden: int = 64, dropout: float = 0.35):
        super().__init__()
        # 1. Multi-scale spatial-temporal feature extraction (CNN Block)
        self.conv1 = nn.Conv1d(n_ch, cnn_filters[0], kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(cnn_filters[0])

        self.conv2 = nn.Conv1d(cnn_filters[0], cnn_filters[1], kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(cnn_filters[1])

        self.pool = nn.MaxPool1d(kernel_size=2)

        # 2. Bidirectional Temporal Context Extraction (BiLSTM Block)
        self.lstm = nn.LSTM(
            input_size=cnn_filters[1],
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        # 3. Dual-Pooled (Mean + Max) Classifier Head
        self.fc1 = nn.Linear(lstm_hidden * 4, 64)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: (B, C, WIN)
        # --- CNN Block ---
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.pool(h)

        h = F.gelu(self.bn2(self.conv2(h)))
        h = self.pool(h)

        # --- BiLSTM Block ---
        if h.is_cuda:
            self.lstm.flatten_parameters()
        h = h.permute(0, 2, 1)              # (B, seq_len, channels)
        lstm_out, _ = self.lstm(h)          # (B, seq_len, 2 * lstm_hidden)

        # Dual Global Mean + Global Max Pooling along time axis
        h_pool = torch.cat([lstm_out.mean(dim=1), lstm_out.amax(dim=1)], dim=1)

        # --- Classifier Block ---
        h_pool = F.gelu(self.fc1(h_pool))
        h_pool = self.dropout(h_pool)
        return self.head(h_pool).squeeze(1)


@dataclass
class Sample:
    stream: int
    start_s: float
    end_s: float
    label: int
    group: str = ""           # source group used by ``shares`` in ``train_cnn`` (e.g. "pos", "hard", "easy")


def group_weights(samples: list[Sample], shares: dict[str, float]) -> np.ndarray:
    """Per-sample weights so that each group's total weight follows ``shares``; mean weight 1."""
    g = np.array([x.group for x in samples])
    w = np.zeros(len(samples))
    for name, share in shares.items():
        m = g == name
        if m.any():
            w[m] = share / m.sum()
    if (w == 0).any():
        raise ValueError(f"groups without a share: {sorted(set(g[w == 0]))}")
    return w * len(w) / w.sum()


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Amplitude change (shift of the log/standardised curves) and random radar drop."""
    x = x.copy()
    x[:20] += rng.normal(0, 0.15)
    if rng.random() < 0.2:
        r = rng.integers(3)
        for base in (0, 6, 12):
            x[base + r] = x[base + r + 3] = 0.0     # one radar, both channel kinds (diff r, ema r)
    return x


@dataclass
class Normaliser:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, inputs: list[StreamInput]) -> "Normaliser":
        c = np.concatenate([i.curves[:, ::25] for i in inputs], axis=1)
        return cls(c.mean(axis=1), c.std(axis=1) + 1e-6)

    def apply(self, inp: StreamInput) -> StreamInput:
        return StreamInput(((inp.curves - self.mean[:, None]) / self.std[:, None]).astype(np.float32), inp.prob)


class UWBDataset(Dataset):
    def __init__(self, inputs, samples, y, sw, jitter_s, seed):
        self.inputs = inputs
        self.samples = samples
        self.y = y
        self.sw = sw
        self.jitter_s = jitter_s
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        jitter = self.rng.uniform(-self.jitter_s, self.jitter_s)
        x = window(self.inputs[sample.stream], sample.start_s, sample.end_s, jitter)
        x = augment(x, self.rng)
        return torch.from_numpy(x), self.y[idx], self.sw[idx]


def train_cnn(inputs: list[StreamInput], samples: list[Sample], epochs: int = 25, batch: int = 64, lr: float = 1e-3,
              seed: int = 0, jitter_s: float = 0.5, verbose: bool = False, shares: dict[str, float] | None = None) -> CNN:
    """``shares``: total weight of each sample group (see ``group_weights``); without it, positives are
    up-weighted to balance the negatives."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    model = CNN(inputs[0].n_channels).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3, fused=use_cuda)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)
    y = np.array([s.label for s in samples], dtype=np.float32)

    if shares is None:
        sw = np.ones(len(samples), dtype=np.float32)
        pos_weight = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    else:
        sw = group_weights(samples, shares).astype(np.float32)
        loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    loss_fn = loss_fn.to(device)
    dataset = UWBDataset(inputs, samples, y, sw, jitter_s, seed)
    dataloader = DataLoader(
        dataset,
        batch_size=batch,
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda,
        generator=torch.Generator().manual_seed(seed),
    )

    for ep in range(epochs):
        model.train()
        total = 0.0
        for xb, yb, weight_b in dataloader:
            xb = xb.to(device, non_blocking=use_cuda)
            yb = yb.to(device, non_blocking=use_cuda)
            weight_b = weight_b.to(device, non_blocking=use_cuda)

            opt.zero_grad(set_to_none=True)
            loss = (loss_fn(model(xb), yb) * weight_b).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * xb.size(0)
        scheduler.step()
        if verbose:
            print(f"    epoch {ep + 1}: loss {total / len(samples):.4f}", flush=True)

    return model.eval().cpu()


@torch.no_grad()
def predict(model: CNN, inp: StreamInput, events: list[dict]) -> np.ndarray:
    if not events:
        return np.empty(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    xb = torch.from_numpy(np.stack([window(inp, e["t_start"], e["t_end"]) for e in events])).to(device)
    out = torch.sigmoid(model(xb)).cpu().numpy()
    model.cpu()
    return out
