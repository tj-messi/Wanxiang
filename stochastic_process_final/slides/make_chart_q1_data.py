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
TEAL = "#0D7366"
MINT = "#CDEBE4"
AMBER_LINE = "#C87422"
AMBER_TEXT = "#8C4A0B"
AMBER_BG = "#FAEAD4"
MUTED = "#475569"
GRID = "#DCE4EC"
HEADER_BG = "#F3F7FB"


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

    fig = plt.figure(figsize=(6.30, 2.28), dpi=300, facecolor="#F8FAFC")

    # Outer soft-rounded background card
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")
    bg_ax.add_patch(FancyBboxPatch(
        (0.006, 0.015), 0.988, 0.970,
        boxstyle="round,pad=0.0,rounding_size=0.035",
        facecolor="#F4F8FB", edgecolor="#D8E2EC", linewidth=0.9,
    ))

    # Top header text
    bg_ax.text(0.028, 0.905, "真实电站 station00  ·  2019 年 5 月 7 日至 5 月 14 日",
               ha="left", va="center", fontsize=8.4, fontweight="bold", color=NAVY)
    bg_ax.text(0.972, 0.905, "PVOD 实测数据示例 / 每 15 分钟一个点",
               ha="right", va="center", fontsize=7.0, color=MUTED)

    # Inner plot axes (white canvas)
    ax = fig.add_axes([0.070, 0.155, 0.906, 0.595], facecolor="white")
    ax.set_xlim(0, 768)
    ax.set_ylim(0, 6.3)

    # Cream shaded prediction day (672..768)
    ax.axvspan(672, 768, color=AMBER_BG, alpha=0.88, zorder=1)

    # Subtle horizontal grid and daily vertical separators
    for gy in [2, 4, 6]:
        ax.axhline(gy, color=GRID, linewidth=0.6, zorder=0)
    for dx in range(96, 672, 96):
        ax.axvline(dx, color=GRID, linewidth=0.7, zorder=1)

    # Teal power series fill + curve
    ax.fill_between(x, 0, y, color=MINT, alpha=0.85, zorder=2)
    ax.plot(x, y, color=TEAL, linewidth=1.35, zorder=3)

    # Warm amber divider separating history vs prediction day
    ax.axvline(672, color=AMBER_LINE, linewidth=1.3, zorder=4)

    # Centered title over history zone
    ax.text(336, 5.58, "历史 7 天  ·  已知 672 个功率值",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=TEAL, zorder=5,
            bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor="none", alpha=0.92))

    # Centered annotation inside prediction day
    ax.text(720, 3.05, "预测日\n仅用历史\n↓\n输出 96 点",
            ha="center", va="center", fontsize=7.0, fontweight="bold",
            color=AMBER_TEXT, linespacing=1.42, zorder=5)

    # Minimal y-axis label & ticks
    ax.set_yticks([0, 2, 4, 6])
    ax.set_yticklabels(["0", "2", "4", "6"], fontsize=6.8, color=MUTED)
    bg_ax.text(0.030, 0.790, "功率", ha="left", va="center", fontsize=7.0, fontweight="bold", color=NAVY)

    # Clean day labels centered under each 96-step day block
    day_labels = ["5/7", "5/8", "5/9", "5/10", "5/11", "5/12", "5/13", "5/14"]
    tick_pos = [48 + 96 * i for i in range(8)]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(day_labels, fontsize=7.0, color=MUTED)
    # Highlight prediction day label
    ax.get_xticklabels()[-1].set_color(AMBER_TEXT)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="x", length=0, pad=5)
    ax.tick_params(axis="y", length=0, pad=4)

    # Minimal spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.spines["bottom"].set_linewidth(0.75)

    OUT_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, facecolor="#F8FAFC", pad_inches=0)
    plt.close(fig)
    print(f"OK: saved {OUT_PATH}")


if __name__ == "__main__":
    main()
