#!/usr/bin/env python3
"""Generate Multi-Agent System paper style cream-palette pipeline illustrations.

Typography matches the reference Multi-Agent System architecture diagram:
  - Calibri (humanist sans): titles, pill badges, card titles, button labels
  - Georgia italic (serif): explanatory subtitles, callouts, notes
  - Consolas (monospace): code/params, metrics, Artifact Pool tags, feature names

Outputs (exact 5.45 x 3.86 in, 300 DPI):
  - charts_v2/fig_u_q1_workflow.png  (Agentic Workflow + Agent/Artifact Pool + real mini thumbnail)
  - charts_v2/fig_u_q3_model.png     (3-State HMM with weather pictograms, physics & smoothing icons)
"""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

SL = Path(__file__).resolve().parent
ROOT = SL.parent
OUT = SL / "charts_v2"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(SL))

from mas_icons import (  # noqa: E402
    icon_check,
    icon_cloud,
    icon_doc,
    icon_gear,
    icon_lock,
    icon_magnifier,
    icon_moon,
    icon_partly_cloudy,
    icon_robot,
    icon_scale,
    icon_slider,
    icon_snowflake,
    icon_solar,
    icon_sun,
    icon_trophy,
    pill_badge,
    shadow_rbox,
)

# 3-tier reference typography
FONT_SANS = "Calibri"
FONT_SERIF = "Georgia"
FONT_MONO = "Consolas"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Calibri", "Segoe UI", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
})

# Shared warm cream academic palette
CREAM_BG = "#FFFDF9"
TOP_BG = "#FAF4EA"
SAND_BG = "#FCF9F3"
BORDER_WARM = "#D6C9B8"
INK = "#272A3A"
INK_SUB = "#5B6270"

SLATE_EC = "#4A6A94"
SLATE_BG = "#F3F6FA"
SLATE_CHIP = "#E5ECF5"

CARAMEL_EC = "#B8733E"
CARAMEL_BG = "#FCF6EF"
CARAMEL_CHIP = "#F3E4D3"

SAGE_EC = "#4E7D5E"
SAGE_BG = "#F2F7F3"
SAGE_CHIP = "#DFECE3"

CORAL = "#B8533E"
CORAL_BG = "#FAECE8"
PEACH_ACTIVE = "#F6E7D7"


def _arrow(ax, x1, y1, x2, y2, color=INK_SUB, lw=0.9, rad=0.0, ls="-", zorder=5):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=2.9,head_width=1.75",
        connectionstyle=f"arc3,rad={rad}",
        color=color, lw=lw, linestyle=ls, mutation_scale=1.0, zorder=zorder,
    ))


def _token_box(ax, x, y, w, h, fc="white", ec="#B8C4D4", lw=0.75, zorder=3):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=0.9",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    ))


def _draw_legend_strip(ax, items, right_edge=97.6, y_bot=94.3, h=4.1, gap=1.2):
    """Right-align legend chips cleanly so the rightmost chip touches right_edge."""
    cur_right = right_edge
    for width, lbl, draw_fn in reversed(items):
        x0 = cur_right - width
        ax.add_patch(FancyBboxPatch(
            (x0, y_bot), width, h,
            boxstyle="round,pad=0,rounding_size=1.2",
            fc=TOP_BG, ec=BORDER_WARM, lw=0.65, zorder=2,
        ))
        icon_x = x0 + 2.0
        draw_fn(icon_x, y_bot + h / 2)
        ax.text(icon_x + 1.65, y_bot + h / 2, lbl, ha="left", va="center",
                fontfamily=FONT_SANS, fontsize=4.85, color=INK, fontweight="bold", zorder=3)
        cur_right = x0 - gap


def make_q1_workflow() -> None:
    fig = plt.figure(figsize=(5.45, 3.86), facecolor=CREAM_BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=CREAM_BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ── Top Title & Icon Legend Strip (y=92..99) ───────────────────────
    ax.text(2.4, 96.35, "PHASE 1–3: Agentic Rolling Pipeline",
            ha="left", va="center", fontfamily=FONT_SANS,
            fontsize=8.5, fontweight="bold", color=INK)

    legend_specs = [
        (10.0, "Agent", lambda cx, cy: icon_robot(ax, cx, cy, s=1.32, color=SLATE_EC)),
        (12.2, "Det. Code", lambda cx, cy: icon_gear(ax, cx, cy, s=1.18, color=SLATE_EC)),
        (10.4, "Frozen", lambda cx, cy: icon_snowflake(ax, cx, cy, s=1.15, color="#3A7CA5")),
        (10.2, "Report", lambda cx, cy: icon_doc(ax, cx, cy, s=1.10, color=SAGE_EC)),
    ]
    _draw_legend_strip(ax, legend_specs, right_edge=97.6, y_bot=94.3, h=4.1, gap=1.0)

    # ── Top Data Timeline Card (y=80.6..91.2) ──────────────────────────
    shadow_rbox(ax, 2.4, 80.6, 95.2, 10.6, fc=TOP_BG, ec=BORDER_WARM, lw=0.85, r=1.6)
    bar_x, bar_y, bar_w, bar_h = 4.2, 85.0, 91.6, 4.6
    for off, frac, fc, lbl in [
        (0.0, 0.60, SLATE_EC, "Train 60% (9,481 pts)"),
        (0.60, 0.20, CARAMEL_EC, "Val 20% (3,160)"),
        (0.80, 0.20, SAGE_EC, "Test 20% (3,161)"),
    ]:
        ax.add_patch(FancyBboxPatch(
            (bar_x + bar_w * off + 0.12, bar_y), bar_w * frac - 0.24, bar_h,
            boxstyle="round,pad=0,rounding_size=0.8",
            facecolor=fc, edgecolor="white", linewidth=0.7, zorder=2,
        ))
        ax.text(bar_x + bar_w * (off + frac / 2), bar_y + bar_h / 2, lbl,
                ha="center", va="center", fontfamily=FONT_SANS,
                fontsize=5.6, fontweight="bold", color="white", zorder=3)
    ax.text(4.4, 82.6, r"Input: past 7d power only (672 $\rightarrow$ 96 steps), no future NWP",
            ha="left", va="center", fontfamily=FONT_SERIF, fontstyle="italic",
            fontsize=4.75, color=INK_SUB)
    ax.text(95.6, 82.6, "station00 · 15min · 065315cc",
            ha="right", va="center", fontfamily=FONT_MONO, fontsize=4.55, color=INK_SUB)

    # Arrows from timeline
    _arrow(ax, 33.5, 80.3, 33.5, 76.6, SLATE_EC, 1.0)
    _arrow(ax, 81.8, 80.3, 81.8, 76.6, "#8D7D6A", 0.85, ls="--")

    # ── LEFT COLUMN (x=2.4..64.0): 3-Stage Pipeline ────────────────────

    # Module A: In-Train Tuning (y=50.5..74.8)
    shadow_rbox(ax, 2.4, 50.5, 61.6, 24.3, fc=SLATE_BG, ec=SLATE_EC, lw=1.05, r=1.9)
    pill_badge(ax, 4.4, 72.5, 23.6, 4.2, "A. In-Train Tuning", ec=SLATE_EC, fc="white",
               fs=6.05, fontfamily=FONT_SANS, fontweight="bold")
    ax.add_patch(FancyBboxPatch((47.2, 70.6), 15.0, 2.8, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=PEACH_ACTIVE, ec="#DEC2A3", lw=0.6, zorder=2))
    ax.text(54.7, 72.0, "HPO active", ha="center", va="center",
            fontfamily=FONT_MONO, fontsize=4.45, color=CARAMEL_EC, fontweight="bold", zorder=3)

    # Row M1: SeasonalNaive
    ax.text(4.3, 65.4, "M1", ha="left", va="center", fontfamily=FONT_SANS,
            fontsize=6.2, fontweight="bold", color=INK)
    _token_box(ax, 8.6, 62.6, 13.4, 5.6, fc="white", ec="#B8C4D4")
    icon_doc(ax, 10.7, 65.4, s=1.05, color="#707D8F")
    ax.text(16.6, 65.4, "Baseline", ha="center", va="center",
            fontfamily=FONT_SANS, fontsize=4.9, fontweight="bold", color=INK, zorder=4)
    _arrow(ax, 22.2, 65.4, 24.1, 65.4, "#7A869A", 0.75)

    _token_box(ax, 24.3, 62.6, 14.9, 5.6, fc="white", ec="#B8C4D4")
    tx = np.linspace(0, 1, 18)
    ax.plot(25.5 + tx * 4.2, 64.1 + np.sin(np.pi * tx) ** 1.4 * 2.6, color=SAGE_EC, lw=0.95, zorder=4)
    ax.text(34.2, 65.4, "Prev Day", ha="center", va="center",
            fontfamily=FONT_SANS, fontsize=4.85, color=INK, zorder=4)
    _arrow(ax, 39.4, 65.4, 41.3, 65.4, "#7A869A", 0.75)

    _token_box(ax, 41.5, 62.6, 20.5, 5.6, fc="#F8F9FA", ec="#C7CFD9")
    icon_lock(ax, 43.8, 65.4, s=0.98, color="#6B7785", fill="#EDF0F3")
    ax.text(53.4, 65.4, "0-param (fixed)", ha="center", va="center",
            fontfamily=FONT_MONO, fontsize=4.2, color=INK_SUB, fontweight="bold", zorder=4)

    # Row M2: AutoRidge (peach active highlight band)
    ax.add_patch(FancyBboxPatch((8.0, 54.0), 54.6, 7.2, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=PEACH_ACTIVE, ec="none", alpha=0.88, zorder=1.8))
    ax.text(4.3, 57.6, "M2", ha="left", va="center", fontfamily=FONT_SANS,
            fontsize=6.2, fontweight="bold", color=SLATE_EC)

    _token_box(ax, 8.6, 54.8, 15.6, 5.6, fc="white", ec=SLATE_EC, lw=0.8)
    icon_gear(ax, 10.8, 57.6, s=1.05, color=SLATE_EC)
    ax.text(17.7, 57.6, "91-Win CV", ha="center", va="center",
            fontfamily=FONT_SANS, fontsize=4.75, fontweight="bold", color=INK, zorder=4)
    _arrow(ax, 24.4, 57.6, 26.5, 57.6, SLATE_EC, 0.8)

    _token_box(ax, 26.7, 54.8, 13.8, 5.6, fc="white", ec=CARAMEL_EC, lw=0.8)
    icon_magnifier(ax, 29.0, 57.6, s=1.0, color=CARAMEL_EC)
    ax.text(35.1, 57.6, "3 Trials", ha="center", va="center",
            fontfamily=FONT_SANS, fontsize=4.85, fontweight="bold", color=CARAMEL_EC, zorder=4)
    _arrow(ax, 40.7, 57.6, 42.8, 57.6, SLATE_EC, 0.8)

    _token_box(ax, 43.0, 54.8, 19.0, 5.6, fc=SLATE_CHIP, ec=SLATE_EC, lw=0.85)
    icon_lock(ax, 45.1, 57.6, s=0.95, color=SLATE_EC, fill="white")
    ax.text(54.0, 57.6, "lag=96, α=4.56", ha="center", va="center",
            fontfamily=FONT_MONO, fontsize=4.15, fontweight="bold", color=SLATE_EC, zorder=4)

    ax.text(33.2, 52.1, "train split only (h=96, step=96); no tuning on val / test",
            ha="center", va="center", fontfamily=FONT_SERIF, fontstyle="italic",
            fontsize=4.5, color=INK_SUB, zorder=3)

    # Arrow A -> B
    _arrow(ax, 33.2, 50.2, 33.2, 46.2, CARAMEL_EC, 1.05)

    # Module B: Validation Selection (y=25.8..44.2)
    shadow_rbox(ax, 2.4, 25.8, 61.6, 18.4, fc=CARAMEL_BG, ec=CARAMEL_EC, lw=1.05, r=1.9)
    pill_badge(ax, 4.4, 42.1, 27.0, 4.2, "B. Validation Selection", ec=CARAMEL_EC, fc="white",
               fs=6.05, fontfamily=FONT_SANS, fontweight="bold")
    ax.text(62.2, 41.8, "frozen HPO · MAE rank", ha="right", va="center",
            fontfamily=FONT_MONO, fontsize=4.3, fontweight="bold", color=CARAMEL_EC)

    # Left scale comparison card
    _token_box(ax, 4.4, 27.8, 20.6, 12.2, fc="white", ec="#DEC4AA", lw=0.8)
    icon_scale(ax, 14.7, 36.2, s=2.1, color=CARAMEL_EC)
    ax.text(14.7, 31.6, "32 Rolling Wins", ha="center", va="center",
            fontfamily=FONT_SANS, fontsize=5.15, fontweight="bold", color=INK, zorder=4)
    ax.text(14.7, 29.3, "history updates only", ha="center", va="center",
            fontfamily=FONT_SERIF, fontstyle="italic", fontsize=4.25, color=INK_SUB, zorder=4)

    _arrow(ax, 25.3, 33.9, 27.4, 33.9, CARAMEL_EC, 0.85)

    # Right leaderboard card
    _token_box(ax, 27.6, 27.8, 34.4, 12.2, fc="white", ec=CARAMEL_EC, lw=0.85)
    # Row 1: winner
    _token_box(ax, 28.8, 34.2, 32.0, 4.7, fc=SAGE_CHIP, ec=SAGE_EC, lw=0.8, zorder=4)
    icon_check(ax, 30.8, 36.55, s=0.92, color=SAGE_EC, fill="white", zorder=5)
    ax.text(32.7, 36.55, "AutoRidge", ha="left", va="center", fontfamily=FONT_SANS,
            fontsize=5.2, fontweight="bold", color=SAGE_EC, zorder=5)
    ax.text(53.8, 36.55, "MAE 0.4993", ha="right", va="center", fontfamily=FONT_MONO,
            fontsize=4.4, fontweight="bold", color=INK, zorder=5)
    icon_trophy(ax, 56.2, 36.55, s=1.02, color=CARAMEL_EC, zorder=5)
    ax.text(59.0, 36.55, "#1", ha="center", va="center", fontfamily=FONT_MONO,
            fontsize=4.5, fontweight="bold", color=CARAMEL_EC, zorder=5)

    # Row 2: runner-up
    _token_box(ax, 28.8, 28.8, 32.0, 4.6, fc="#FAF8F5", ec="#DDD3C7", lw=0.7, zorder=4)
    ax.text(32.7, 31.1, "SeasonalNaive", ha="left", va="center", fontfamily=FONT_SANS,
            fontsize=5.0, color=INK_SUB, zorder=5)
    ax.text(53.8, 31.1, "MAE 0.5082", ha="right", va="center", fontfamily=FONT_MONO,
            fontsize=4.35, color=INK_SUB, zorder=5)
    ax.text(58.4, 31.1, "#2", ha="center", va="center", fontfamily=FONT_MONO,
            fontsize=4.45, color=INK_SUB, zorder=5)

    # Arrow B -> C
    _arrow(ax, 33.2, 25.5, 33.2, 21.5, SAGE_EC, 1.05)

    # Module C: Frozen Test Eval (y=3.2..19.5)
    shadow_rbox(ax, 2.4, 3.2, 61.6, 16.3, fc=SAGE_BG, ec=SAGE_EC, lw=1.05, r=1.9)
    pill_badge(ax, 4.4, 17.4, 26.6, 4.2, "C. Frozen Test Eval", ec=SAGE_EC, fc="white",
               fs=6.05, fontfamily=FONT_SANS, fontweight="bold")
    icon_snowflake(ax, 60.8, 17.3, s=1.15, color="#3A7CA5")

    c_steps = [
        (4.4, 17.6, "Refit Once", "train + val", FONT_SERIF, "italic",
         lambda cx, cy: icon_gear(ax, cx, cy, s=1.25, color=SLATE_EC)),
        (24.4, 17.6, "Freeze Weights", "no param updates", FONT_SERIF, "italic",
         lambda cx, cy: icon_snowflake(ax, cx, cy, s=1.20, color="#3A7CA5")),
        (44.4, 17.6, "32-Win Test", "0.3504 (−6%)", FONT_MONO, "normal",
         lambda cx, cy: icon_check(ax, cx, cy, s=1.15, color=SAGE_EC)),
    ]
    for si, (sx, sw, st, ss, sfont, sstyle, dfn) in enumerate(c_steps):
        sfc = SAGE_CHIP if si == 2 else "white"
        sec = SAGE_EC if si == 2 else "#B4CABB"
        _token_box(ax, sx, 5.2, sw, 10.6, fc=sfc, ec=sec, lw=0.8)
        dfn(sx + sw / 2, 13.0)
        ax.text(sx + sw / 2, 9.2, st, ha="center", va="center", fontfamily=FONT_SANS,
                fontsize=5.25, fontweight="bold",
                color=SAGE_EC if si == 2 else INK, zorder=4)
        ax.text(sx + sw / 2, 6.7, ss, ha="center", va="center", fontfamily=sfont,
                fontstyle=sstyle, fontsize=4.35 if sfont == FONT_MONO else 4.45,
                color=INK_SUB if si < 2 else SAGE_EC,
                fontweight="bold" if si == 2 else "normal", zorder=4)
        if si < 2:
            _arrow(ax, sx + sw + 0.3, 10.5, c_steps[si + 1][0] - 0.3, 10.5, SAGE_EC, 0.85)

    # ── RIGHT VERTICAL COLUMN (x=66.4..97.6): Agent Pool & Report ────
    shadow_rbox(ax, 66.4, 3.2, 31.2, 71.6, fc=SAND_BG, ec="#C9B9A5", lw=1.0, r=2.0)
    pill_badge(ax, 68.4, 72.5, 27.2, 4.2, "D. Agent & Artifact Pool", ec="#8B6F4E", fc="white",
               fs=5.65, fontfamily=FONT_SANS, fontweight="bold")

    # Top Agent Orchestrator box
    _token_box(ax, 68.6, 56.4, 26.8, 13.8, fc="white", ec=SLATE_EC, lw=0.85)
    icon_robot(ax, 73.6, 65.4, s=2.15, color=SLATE_EC)
    ax.text(85.8, 66.6, "Orchestrator", ha="center", va="center", fontfamily=FONT_SANS,
            fontsize=5.75, fontweight="bold", color=INK, zorder=4)
    ax.text(85.8, 63.4, "LLM calls tools only", ha="center", va="center",
            fontfamily=FONT_SERIF, fontstyle="italic", fontsize=4.35, color=INK_SUB, zorder=4)
    ax.add_patch(FancyBboxPatch((70.2, 57.6), 23.6, 3.4, boxstyle="round,pad=0,rounding_size=0.9",
                                fc=CORAL_BG, ec=CORAL, lw=0.65, zorder=4))
    ax.text(82.0, 59.3, "No Ranking Override", ha="center", va="center", fontfamily=FONT_SANS,
            fontsize=4.9, fontweight="bold", color=CORAL, zorder=5)

    # Dashed orchestration connectors to A, B, C
    _arrow(ax, 66.5, 62.6, 63.8, 62.6, SLATE_EC, 0.9, ls="--")
    _arrow(ax, 66.5, 35.0, 63.8, 35.0, CARAMEL_EC, 0.9, ls="--")
    _arrow(ax, 66.5, 11.4, 63.8, 11.4, SAGE_EC, 0.9, ls="--")

    # Middle Artifact Pool (3 stacked document cards)
    ax.text(82.0, 53.6, "Artifact Pool", ha="center", va="center",
            fontfamily=FONT_SANS, fontsize=5.55, fontweight="bold", color="#7A6248")
    pool_cards = [
        (46.2, "CFG", "lag=96, α=4.562", SLATE_EC, SLATE_CHIP),
        (39.4, "VAL", "#1 MAE 0.4993", CARAMEL_EC, CARAMEL_CHIP),
        (32.6, "WGT", "Frozen · 32 wins", SAGE_EC, SAGE_CHIP),
    ]
    for py, tag, desc, ec, fc in pool_cards:
        _token_box(ax, 68.6, py, 26.8, 5.6, fc="white", ec=ec, lw=0.75)
        icon_doc(ax, 71.1, py + 2.8, s=1.12, color=ec, fill=fc)
        ax.text(73.7, py + 2.8, tag, ha="left", va="center", fontfamily=FONT_MONO,
                fontsize=4.35, fontweight="bold", color=ec, zorder=4)
        ax.text(94.1, py + 2.8, desc, ha="right", va="center", fontfamily=FONT_MONO,
                fontsize=4.05, color=INK, zorder=4)

    # Bottom Real Data Mini-Thumbnail (May 14 actual vs Ridge vs Naive!)
    ax.text(82.0, 29.8, "Auto Report: Test Curve", ha="center", va="center",
            fontfamily=FONT_SANS, fontsize=5.2, fontweight="bold", color=SAGE_EC)
    _token_box(ax, 68.6, 5.4, 26.8, 22.8, fc="white", ec="#B4CABB", lw=0.8)

    sw_csv = ROOT / "q1_q2_pvod" / "tables" / "q1" / "single_window.csv"
    sw = pd.read_csv(sw_csv)
    mini = fig.add_axes([0.702, 0.118, 0.236, 0.145], facecolor="#FAFCFB")
    xx = np.arange(len(sw))
    mini.plot(xx, sw["y"], color="#132B47", lw=1.0, label="Obs")
    mini.plot(xx, sw["SeasonalNaive"], color="#6E7F96", lw=0.75, ls="--", label="Naive")
    mini.plot(xx, sw["AutoRidge"], color="#C84B31", lw=0.9, label="Ridge")
    mini.set_xticks([])
    mini.set_yticks([])
    mini.set_xlim(12, 72)
    mini.set_ylim(-0.15, 5.1)
    for sp in ("top", "right"):
        mini.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        mini.spines[sp].set_color("#CBD5E1")
        mini.spines[sp].set_linewidth(0.55)
    leg = mini.legend(loc="upper right", fontsize=4.0, frameon=False,
                      handlelength=1.0, labelspacing=0.15)
    for txt in leg.get_texts():
        txt.set_fontfamily(FONT_SANS)

    # Mini footer badge under thumbnail
    icon_doc(ax, 71.2, 8.2, s=0.98, color=SAGE_EC, fill=SAGE_CHIP)
    ax.text(83.6, 8.2, "May 14 · Ridge MAE 0.339", ha="center", va="center",
            fontfamily=FONT_MONO, fontsize=3.85, fontweight="bold", color=SAGE_EC, zorder=4)

    fig.savefig(OUT / "fig_u_q1_workflow.png", dpi=300, facecolor=CREAM_BG, bbox_inches=None, pad_inches=0)
    plt.close(fig)


def make_q3_model() -> None:
    fig = plt.figure(figsize=(5.45, 3.86), facecolor=CREAM_BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=CREAM_BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ── Top Title & Icon Legend Strip ──────────────────────────────────
    ax.text(2.4, 96.35, "Q3: Physics-Guided 3-State HMM Pipeline",
            ha="left", va="center", fontfamily=FONT_SANS,
            fontsize=8.3, fontweight="bold", color=INK)
    q3_legend = [
        (10.6, "Physics", lambda cx, cy: icon_solar(ax, cx, cy, s=1.12, color=SAGE_EC)),
        (10.6, "3-HMM", lambda cx, cy: icon_partly_cloudy(ax, cx, cy, s=1.02)),
        (12.2, "Smooth α", lambda cx, cy: icon_slider(ax, cx, cy, s=1.08, color=SAGE_EC)),
        (10.0, "Causal", lambda cx, cy: icon_lock(ax, cx, cy, s=1.02, color=CORAL)),
    ]
    _draw_legend_strip(ax, q3_legend, right_edge=97.6, y_bot=94.3, h=4.1, gap=0.95)

    # ── Module A: Causal Input & Detrending (y=67.2..91.2) ─────────────
    shadow_rbox(ax, 2.4, 67.2, 95.2, 24.0, fc=SLATE_BG, ec=SLATE_EC, lw=1.05, r=2.0)
    pill_badge(ax, 4.4, 88.9, 33.2, 4.2, "A. Causal Input & Detrending", ec=SLATE_EC, fc="white",
               fs=5.95, fontfamily=FONT_SANS, fontweight="bold")
    icon_lock(ax, 74.0, 88.8, s=1.02, color=CORAL, fill=CORAL_BG)
    ax.text(76.0, 88.8, "Target Actuals Masked", ha="left", va="center",
            fontfamily=FONT_SANS, fontsize=5.0, fontweight="bold", color=CORAL)

    # Left mini 7-day + forecast wave box
    _token_box(ax, 4.4, 69.6, 37.6, 16.5, fc="white", ec="#BCC9DA", lw=0.8)
    hx = np.linspace(0, 1, 56)
    hy = np.clip(np.sin(np.pi * (hx * 7 % 1)) ** 1.4 * np.repeat([0.9, 0.85, 0.5, 0.3, 0.4, 0.7, 0.8], 8), 0, 1)
    ax.plot(6.0 + hx * 24.6, 72.5 + hy * 8.2, color=SLATE_EC, lw=1.05, zorder=4)
    fx = np.linspace(0, 1, 14)
    ax.plot(31.2 + fx * 9.0, 72.5 + np.sin(np.pi * fx) ** 1.3 * 0.74 * 8.2, color=CARAMEL_EC, lw=1.15, ls="--", zorder=4)
    ax.plot([30.9, 30.9], [71.8, 83.2], color=CORAL, lw=0.8, ls=":", zorder=4)
    ax.text(18.3, 84.0, "Past 7d History", ha="center", va="center",
            fontfamily=FONT_SANS, fontsize=5.4, color=INK, fontweight="bold", zorder=4)
    ax.text(35.8, 84.0, "Next-Day NWP", ha="center", va="center",
            fontfamily=FONT_SANS, fontsize=4.85, color=CARAMEL_EC, fontweight="bold", zorder=4)
    ax.text(18.3, 71.0, "Day d−7 .. d−1", ha="center", va="center",
            fontfamily=FONT_MONO, fontsize=4.35, color=INK_SUB, zorder=4)
    ax.text(35.8, 71.0, "Masked", ha="center", va="center",
            fontfamily=FONT_SERIF, fontstyle="italic", fontsize=4.6, color=CORAL, zorder=4)

    _arrow(ax, 42.4, 77.8, 45.6, 77.8, SLATE_EC, 0.95)

    # Right physics + 4 feature token pills
    _token_box(ax, 46.0, 69.6, 49.4, 16.5, fc="white", ec=SLATE_EC, lw=0.85)
    icon_solar(ax, 50.8, 82.0, s=1.8, color=SAGE_EC)
    ax.text(72.8, 83.2, "3-Param Physics + Clear-Sky", ha="center", va="center",
            fontfamily=FONT_SANS, fontsize=5.95, fontweight="bold", color=INK, zorder=4)
    ax.text(72.8, 80.1, "0.307% nMAE (beats 5-fold GBDT) · detrended", ha="center", va="center",
            fontfamily=FONT_SERIF, fontstyle="italic", fontsize=4.5, color=INK_SUB, zorder=4)

    feat_pills = [
        (47.8, "k_obs", SLATE_CHIP, SLATE_EC),
        (59.6, "σ_obs", SLATE_CHIP, SLATE_EC),
        (71.4, "k_nwp", CARAMEL_CHIP, CARAMEL_EC),
        (83.2, "σ_nwp", CARAMEL_CHIP, CARAMEL_EC),
    ]
    for fx0, flbl, ffc, fec in feat_pills:
        _token_box(ax, fx0, 71.0, 10.6, 4.3, fc=ffc, ec=fec, lw=0.75, zorder=4)
        ax.text(fx0 + 5.3, 73.15, flbl, ha="center", va="center",
                fontfamily=FONT_MONO, fontsize=4.65, fontweight="bold", color=fec, zorder=5)
    ax.text(70.7, 77.15, "4-D daily feature vector", ha="center", va="center",
            fontfamily=FONT_SANS, fontsize=4.95, color=SLATE_EC, fontweight="bold", zorder=4)

    _arrow(ax, 50.0, 66.9, 50.0, 63.0, CARAMEL_EC, 1.05)

    # ── Module B: Standardized 3-State HMM (y=29.2..61.0) ──────────────
    shadow_rbox(ax, 2.4, 29.2, 95.2, 31.8, fc=CARAMEL_BG, ec=CARAMEL_EC, lw=1.05, r=2.0)
    pill_badge(ax, 4.4, 58.7, 36.0, 4.2, "B. Standardized 3-State HMM", ec=CARAMEL_EC, fc="white",
               fs=5.95, fontfamily=FONT_SANS, fontweight="bold")
    ax.text(95.4, 58.5, "Unsupervised EM · Shared Transition", ha="right", va="center",
            fontfamily=FONT_MONO, fontsize=4.25, fontweight="bold", color=CARAMEL_EC)

    # Left: Weather-pictogram HMM transition graph
    _token_box(ax, 4.4, 31.6, 51.0, 24.4, fc="white", ec="#DEC4AA", lw=0.8)
    ax.text(29.9, 54.0, "Latent Weather Markov Chain (stay ≥ 0.64)", ha="center", va="center",
            fontfamily=FONT_SANS, fontsize=5.45, fontweight="bold", color=INK, zorder=4)

    nodes = [
        (13.2, 43.0, "Overcast", "0.30", "#6B7785", "#F0F2F5", "0.756", lambda cx, cy: icon_cloud(ax, cx, cy, s=1.28)),
        (29.9, 43.0, "Cloudy", "0.64", SLATE_EC, SLATE_CHIP, "0.646", lambda cx, cy: icon_partly_cloudy(ax, cx, cy, s=1.28)),
        (46.6, 43.0, "Sunny", "0.91", SAGE_EC, SAGE_CHIP, "0.779", lambda cx, cy: icon_sun(ax, cx, cy, s=1.22)),
    ]
    for nx, ny, nname, nmu, ec, fc, stay, draw_w in nodes:
        ax.add_patch(Ellipse((nx, ny), 10.6, 11.4, facecolor=fc, edgecolor=ec, lw=1.1, zorder=3))
        draw_w(nx, ny + 2.2)
        ax.text(nx, ny - 1.15, nname, ha="center", va="center", fontfamily=FONT_SANS,
                fontsize=4.95, fontweight="bold", color=INK, zorder=4)
        ax.text(nx, ny - 3.6, f"μ={nmu}", ha="center", va="center", fontfamily=FONT_MONO,
                fontsize=4.05, color=INK_SUB, zorder=4)
        ax.add_patch(FancyArrowPatch((nx - 1.9, ny + 5.4), (nx + 1.9, ny + 5.4),
                                     arrowstyle="-|>,head_length=2.6,head_width=1.6",
                                     connectionstyle="arc3,rad=-0.85", color=ec, lw=0.85, zorder=4))
        ax.text(nx, ny + 8.65, stay, ha="center", va="center", fontfamily=FONT_MONO,
                fontsize=4.45, fontweight="bold", color=ec, zorder=4)

    _arrow(ax, 18.7, 44.3, 24.4, 44.3, INK_SUB, 0.78, rad=-0.22)
    ax.text(21.55, 46.8, "0.20", ha="center", va="center", fontfamily=FONT_MONO, fontsize=4.2, color=INK_SUB)
    _arrow(ax, 24.4, 41.7, 18.7, 41.7, INK_SUB, 0.78, rad=-0.22)
    ax.text(21.55, 39.2, "0.19", ha="center", va="center", fontfamily=FONT_MONO, fontsize=4.2, color=INK_SUB)
    _arrow(ax, 35.4, 44.3, 41.1, 44.3, INK_SUB, 0.78, rad=-0.22)
    ax.text(38.25, 46.8, "0.16", ha="center", va="center", fontfamily=FONT_MONO, fontsize=4.2, color=INK_SUB)
    _arrow(ax, 41.1, 41.7, 35.4, 41.7, INK_SUB, 0.78, rad=-0.22)
    ax.text(38.25, 39.2, "0.17", ha="center", va="center", fontfamily=FONT_MONO, fontsize=4.2, color=INK_SUB)

    # Bottom z-score standardization badge
    _token_box(ax, 7.0, 32.5, 45.8, 3.4, fc=SLATE_BG, ec=SLATE_EC, lw=0.65, zorder=4)
    icon_scale(ax, 9.8, 34.2, s=1.02, color=SLATE_EC, zorder=5)
    ax.text(31.2, 34.2, "Fold z-score → prevents variance collapse", ha="center", va="center",
            fontfamily=FONT_SANS, fontsize=4.85, fontweight="bold", color=SLATE_EC, zorder=5)

    _arrow(ax, 55.8, 43.8, 58.6, 43.8, CARAMEL_EC, 0.95)

    # Right: Gaussian mixture posterior median card
    _token_box(ax, 59.0, 31.6, 36.4, 24.4, fc="white", ec=CARAMEL_EC, lw=0.9)
    ax.text(77.2, 54.0, "7-Step Filter + NWP → Median", ha="center", va="center",
            fontfamily=FONT_SANS, fontsize=5.35, fontweight="bold", color=INK, zorder=4)
    kx = np.linspace(0.05, 1.05, 140)
    g0 = 0.25 * np.exp(-0.5 * ((kx - 0.30) / 0.08) ** 2)
    g1 = 0.48 * np.exp(-0.5 * ((kx - 0.63) / 0.09) ** 2)
    g2 = 0.30 * np.exp(-0.5 * ((kx - 0.91) / 0.06) ** 2)
    gsum = g0 + g1 + g2
    px = 61.8 + (kx - 0.05) * 30.8
    ax.fill_between(px, 38.8, 38.8 + gsum * 18.8, color=CARAMEL_CHIP, alpha=0.82, zorder=3)
    ax.plot(px, 38.8 + g0 * 18.8, color="#6B7785", lw=0.7, ls=":", zorder=3)
    ax.plot(px, 38.8 + g1 * 18.8, color=SLATE_EC, lw=0.7, ls=":", zorder=3)
    ax.plot(px, 38.8 + g2 * 18.8, color=SAGE_EC, lw=0.7, ls=":", zorder=3)
    ax.plot(px, 38.8 + gsum * 18.8, color=INK, lw=1.15, zorder=4)
    ax.plot([61.8, 92.8], [38.8, 38.8], color="#9AA2AE", lw=0.75, zorder=3)
    med_x = 61.8 + (0.66 - 0.05) * 30.8
    ax.plot([med_x, med_x], [38.8, 50.8], color=CORAL, lw=1.15, ls="--", zorder=5)
    ax.text(med_x + 0.95, 50.0, "Median", ha="left", va="center", fontfamily=FONT_SANS,
            fontsize=5.05, color=CORAL, fontweight="bold", zorder=5)

    # Bottom two crisp badges
    _token_box(ax, 61.0, 33.0, 15.6, 3.8, fc=CORAL_BG, ec=CORAL, lw=0.65, zorder=4)
    ax.text(68.8, 34.9, "MAE → Median", ha="center", va="center", fontfamily=FONT_MONO,
            fontsize=4.25, fontweight="bold", color=CORAL, zorder=5)
    _token_box(ax, 77.8, 33.0, 15.6, 3.8, fc=SAGE_CHIP, ec=SAGE_EC, lw=0.65, zorder=4)
    icon_snowflake(ax, 79.9, 34.9, s=0.82, color="#3A7CA5", zorder=5)
    ax.text(86.8, 34.9, "Causal Only", ha="center", va="center", fontfamily=FONT_SANS,
            fontsize=4.65, fontweight="bold", color=SAGE_EC, zorder=5)

    _arrow(ax, 50.0, 28.9, 50.0, 25.0, SAGE_EC, 1.05)

    # ── Module C: Single-Param Blend & Output (y=2.4..23.0) ────────────
    shadow_rbox(ax, 2.4, 2.4, 95.2, 20.6, fc=SAGE_BG, ec=SAGE_EC, lw=1.05, r=2.0)
    pill_badge(ax, 4.4, 20.8, 34.2, 4.2, "C. Single-Param Blend & Output", ec=SAGE_EC, fc="white",
               fs=5.9, fontfamily=FONT_SANS, fontweight="bold")
    ax.text(95.4, 20.6, "Unified Algorithm · 1 Weight α", ha="right", va="center",
            fontfamily=FONT_MONO, fontsize=4.35, fontweight="bold", color=SAGE_EC)

    # Left smoothing blend card with slider icon
    _token_box(ax, 4.4, 4.8, 36.2, 13.9, fc="white", ec="#B4CABB", lw=0.8)
    icon_slider(ax, 10.6, 16.0, s=1.3, color=SAGE_EC)
    ax.text(25.2, 16.0, "α·Scaled + (1−α)·Smooth", ha="center", va="center",
            fontfamily=FONT_MONO, fontsize=4.45, fontweight="bold", color=INK, zorder=4)
    tx = np.linspace(0, 1, 60)
    gs = np.sin(np.pi * tx) ** 1.25 * 0.72
    gl = gs * (1 + 0.22 * np.sin(9 * tx))
    gb = 0.85 * gl + 0.15 * gs
    ax.plot(6.8 + tx * 31.4, 7.5 + gs * 6.5, color="#9AA2AE", lw=0.85, ls="--", zorder=3)
    ax.plot(6.8 + tx * 31.4, 7.5 + gl * 6.5, color=SLATE_EC, lw=0.9, alpha=0.85, zorder=3)
    ax.plot(6.8 + tx * 31.4, 7.5 + gb * 6.5, color=SAGE_EC, lw=1.35, zorder=4)
    ax.text(22.5, 6.0, "Blue: detail · Gray: smooth · Green: blend", ha="center", va="center",
            fontfamily=FONT_SERIF, fontstyle="italic", fontsize=4.2, color=INK_SUB, zorder=4)

    _arrow(ax, 41.0, 11.75, 44.2, 11.75, SAGE_EC, 0.95)

    # Middle physics conversion card
    _token_box(ax, 44.6, 4.8, 24.4, 13.9, fc="white", ec=SAGE_EC, lw=0.85)
    icon_solar(ax, 56.8, 15.0, s=1.75, color=SAGE_EC)
    ax.text(56.8, 10.6, "Physics Mapping", ha="center", va="center", fontfamily=FONT_SANS,
            fontsize=5.85, fontweight="bold", color=SAGE_EC, zorder=4)
    ax.text(56.8, 7.4, r"+ forecast temp $\rightarrow$ MW", ha="center", va="center",
            fontfamily=FONT_SERIF, fontstyle="italic", fontsize=4.65, color=INK_SUB, zorder=4)

    _arrow(ax, 69.4, 11.75, 72.6, 11.75, SAGE_EC, 0.95)

    # Right output card with check & moon icons
    _token_box(ax, 73.0, 4.8, 22.4, 13.9, fc=SAGE_CHIP, ec=SAGE_EC, lw=0.95)
    icon_check(ax, 79.6, 15.0, s=1.25, color=SAGE_EC, fill="white")
    icon_moon(ax, 88.2, 15.0, s=1.2, color=SLATE_EC)
    ax.text(84.2, 10.6, "96-Pt Output", ha="center", va="center", fontfamily=FONT_SANS,
            fontsize=5.9, fontweight="bold", color=SAGE_EC, zorder=4)
    ax.text(84.2, 7.4, "[0, Cap] · night=0", ha="center", va="center",
            fontfamily=FONT_MONO, fontsize=4.35, color=INK, zorder=4)

    fig.savefig(OUT / "fig_u_q3_model.png", dpi=300, facecolor=CREAM_BG, bbox_inches=None, pad_inches=0)
    plt.close(fig)


if __name__ == "__main__":
    make_q1_workflow()
    make_q3_model()
    print("OK: generated English MAS-style fig_u_q1_workflow.png and fig_u_q3_model.png")
