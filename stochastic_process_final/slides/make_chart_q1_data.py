#!/usr/bin/env python3
"""Generate real-data 7-day-history -> 1-day-prediction window chart for Q1 (P04)."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

SL = Path(__file__).resolve().parent
ROOT = SL.parent
CSV_PATH = ROOT / "q1_q2_pvod" / "Wanxiang" / "packages" / "energy-expert" / "dataset" / "PVOD" / "station00.csv"
OUT_PATH = SL / "charts_v2" / "fig_u_q1_data_window.png"

NAVY = "#132B47"
BLUE_MAIN = "#1D5FA7"
BLUE_DARK = "#16467A"
BLUE_FILL = "#D4E6F9"
BLUE_PRED_BG = "#E2EFFB"
BLUE_MUTED = "#4F6B8A"
BLUE_GRID = "#DCE7F3"
BLUE_CARD_BG = "#F4F8FC"
BLUE_CARD_EC = "#C9DCF0"


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    df["dt"] = pd.to_datetime(df.iloc[:, 0])
    df = df.sort_values("dt").drop_duplicates("dt").reset_index(drop=True)
    gaps = df["dt"].diff()
    last_gap = gaps[gaps > pd.Timedelta(minutes=15)].index.max()
    cont = df.iloc[last_gap:].reset_index(drop=True)

    # Exact 7-day history window preceding P05's representative test window (2019-05-13 17:45)
    start_dt = pd.Timestamp("2019-05-06 17:45:00")
    end_dt = pd.Timestamp("2019-05-13 17:30:00")
    hist = cont[(cont["dt"] >= start_dt) & (cont["dt"] <= end_dt)].reset_index(drop=True)
    assert len(hist) == 672, f"Expected 672 points, got {len(hist)}"
    assert not hist["power"].isna().any(), "Unexpected NaN in history window"

    y = hist["power"].to_numpy(dtype=float)
    x = np.arange(len(y))

    fig = plt.figure(figsize=(4.12, 1.82), dpi=300, facecolor="#FFFFFF")

    # Outer soft-rounded background card
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")
    bg_ax.add_patch(FancyBboxPatch(
        (0.008, 0.018), 0.984, 0.964,
        boxstyle="round,pad=0.0,rounding_size=0.038",
        facecolor=BLUE_CARD_BG, edgecolor=BLUE_CARD_EC, linewidth=0.9,
    ))

    # Top header text
    bg_ax.text(0.032, 0.905, "station00 · 2019-05-07 至 05-14",
               ha="left", va="center", fontsize=7.2, fontweight="bold", color=NAVY)
    bg_ax.text(0.968, 0.905, "每 15 分钟一个点",
               ha="right", va="center", fontsize=5.9, color=BLUE_MUTED)

    # Inner plot axes (white canvas)
    ax = fig.add_axes([0.095, 0.165, 0.875, 0.585], facecolor="white")
    ax.set_xlim(0, 768)
    ax.set_ylim(0, 6.3)

    # Light-blue shaded prediction day (672..768)
    ax.axvspan(672, 768, color=BLUE_PRED_BG, alpha=0.95, zorder=1)

    # Subtle horizontal grid and daily vertical separators
    for gy in [2, 4, 6]:
        ax.axhline(gy, color=BLUE_GRID, linewidth=0.55, zorder=0)
    for dx in range(96, 672, 96):
        ax.axvline(dx, color=BLUE_GRID, linewidth=0.65, zorder=1)

    # Monochrome blue power series fill + curve
    ax.fill_between(x, 0, y, color=BLUE_FILL, alpha=0.88, zorder=2)
    ax.plot(x, y, color=BLUE_MAIN, linewidth=1.35, zorder=3)

    # Deep blue divider separating history vs prediction day
    ax.axvline(672, color=BLUE_DARK, linewidth=1.25, zorder=4)

    # Centered title over history zone
    ax.text(336, 5.55, "历史 7 天 · 已知 672 个功率值",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=BLUE_MAIN, zorder=5,
            bbox=dict(boxstyle="square,pad=0.20", facecolor="white", edgecolor="none", alpha=0.92))

    # Centered annotation inside prediction day
    ax.text(720, 3.05, "预测日\n仅用历史\n↓\n输出 96 点",
            ha="center", va="center", fontsize=6.0, fontweight="bold",
            color=BLUE_DARK, linespacing=1.36, zorder=5)

    # Minimal y-axis label & ticks
    ax.set_yticks([0, 2, 4, 6])
    ax.set_yticklabels(["0", "2", "4", "6"], fontsize=6.0, color=BLUE_MUTED)
    bg_ax.text(0.032, 0.785, "功率", ha="left", va="center", fontsize=6.1, fontweight="bold", color=NAVY)

    # Clean day labels centered under each 96-step day block
    day_labels = ["5/7", "5/8", "5/9", "5/10", "5/11", "5/12", "5/13", "5/14"]
    tick_pos = [48 + 96 * i for i in range(8)]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(day_labels, fontsize=6.0, color=BLUE_MUTED)
    # Highlight prediction day label
    ax.get_xticklabels()[-1].set_color(BLUE_DARK)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="x", length=0, pad=4)
    ax.tick_params(axis="y", length=0, pad=3)

    # Minimal spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B8CFE6")
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_color("#B8CFE6")
    ax.spines["bottom"].set_linewidth(0.75)

    OUT_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, facecolor="#FFFFFF", pad_inches=0)
    plt.close(fig)
    print(f"OK: saved {OUT_PATH}")


if __name__ == "__main__":
    main()
