"""Figure for the frame-groups section (step 00), in English and Vietnamese.

    python report/make_figures_framegroups.py

Writes report/figures/{en,vi}/frame_groups_timeline.pdf from the first two minutes of train_02
(training stream only). Same style as report/make_figures.py.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.ndimage import uniform_filter1d

from uwb_falltrack.analysis import GROUPS, frame_groups, joins
from uwb_falltrack.io import RATE_HZ, load_stream
from uwb_falltrack.preprocess import fill_repeated_frames, frame_difference

OUT = Path(__file__).resolve().parent / "figures"
STREAM, SECONDS = "train_02", 120
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "legend.fontsize": 6.5, "axes.grid": True,
                     "grid.alpha": 0.3, "savefig.bbox": "tight"})

T = {
    "en": dict(strip="(a) Group of every frame", energy="(b) Energy of the frame difference (3 radars, 0.5 s smoothing)",
               t="t (s)", e="energy (log scale)", fall="fall", flagged="fall_flagged", pre="pre_fall",
               post="post_fall", join="join zone (±1 s)", adl="activity (label of the piece)", jl="join centre"),
    "vi": dict(strip="(a) Nhóm của từng frame", energy="(b) Năng lượng hiệu frame (3 radar, làm mượt 0.5 giây)",
               t="t (giây)", e="năng lượng (thang log)", fall="fall", flagged="fall_flagged", pre="pre_fall",
               post="post_fall", join="vùng chỗ nối (±1 giây)", adl="hoạt động (nhãn của đoạn)", jl="tâm chỗ nối"),
}
COLOR = {"fall": "tab:red", "fall_flagged": "tab:orange", "pre_fall": "#9ecae1", "post_fall": "#3182bd",
         "join": "0.55", "adl": "#a1d99b"}


def family(name: str) -> str:
    if name.startswith("join_"):
        return "join"
    return name if name in ("fall", "fall_flagged", "pre_fall", "post_fall") else "adl"


def runs(g: np.ndarray) -> list[tuple[int, int, str]]:
    out, start = [], 0
    for i in range(1, len(g) + 1):
        if i == len(g) or g[i] != g[start]:
            out.append((start, i, GROUPS[g[start]]))
            start = i
    return out


def compute() -> dict:
    n = SECONDS * RATE_HZ
    g = frame_groups(STREAM)[:n]
    cir, _ = load_stream(STREAM)
    diff = frame_difference(fill_repeated_frames(cir[:, :n])).astype(np.float64)
    del cir
    energy = uniform_filter1d((diff ** 2).sum(axis=(0, 2)), 25)
    centres = [j["time"] for j in joins(STREAM) if j["time"] < SECONDS]
    return dict(groups=g, energy=energy, joins=centres)


def plot(d: dict, lang: str) -> None:
    L = T[lang]
    fig, ax = plt.subplots(2, 1, figsize=(8, 3.4), sharex=True, gridspec_kw={"height_ratios": [1, 2.2]})
    for a, b, name in runs(d["groups"]):
        fam = family(name)
        ax[0].axvspan(a / RATE_HZ, b / RATE_HZ, color=COLOR[fam], lw=0)
        width = (b - a) / RATE_HZ
        if fam == "adl" and width >= 6:
            ax[0].text((a + b) / 2 / RATE_HZ, 0.5, name, ha="center", va="center", fontsize=6.5, rotation=0)
        elif fam in ("fall", "fall_flagged") and width >= 0.5:
            ax[0].text((a + b) / 2 / RATE_HZ, 1.08, name, ha="center", va="bottom", fontsize=6.5)
    ax[0].set(yticks=[], ylim=(0, 1), xlim=(0, SECONDS))
    ax[0].set_title(L["strip"], loc="left", pad=14)
    ax[0].grid(False)
    t = np.arange(len(d["energy"])) / RATE_HZ
    ax[1].plot(t, d["energy"], color="k", lw=0.7)
    for j in d["joins"]:
        ax[1].axvline(j, color="0.4", ls=":", lw=0.8)
    ax[1].set(yscale="log", xlabel=L["t"], ylabel=L["e"])
    ax[1].set_title(L["energy"], loc="left")
    handles = [Patch(color=COLOR[k], label=L[lab]) for k, lab in
               (("fall", "fall"), ("fall_flagged", "flagged"), ("pre_fall", "pre"), ("post_fall", "post"),
                ("join", "join"), ("adl", "adl"))]
    handles.append(plt.Line2D([], [], color="0.4", ls=":", lw=0.8, label=L["jl"]))
    fig.legend(handles=handles, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.tight_layout()
    (OUT / lang).mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / lang / "frame_groups_timeline.pdf", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    data = compute()
    for language in ("en", "vi"):
        plot(data, language)
        print(language, "done")
