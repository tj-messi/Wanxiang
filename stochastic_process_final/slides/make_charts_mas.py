#!/usr/bin/env python3
"""Generate Multi-Agent System paper style cream-palette pipeline illustrations.

Outputs (overwriting the P04 and P11 pipeline slots directly at exact 5.45 x 3.86 in, 300 DPI):
  - charts_v2/fig_u_q1_workflow.png  (Agentic Workflow + Agent/Asset Pool + real mini thumbnail)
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

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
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


def make_q1_workflow() -> None:
    # Warm non-blue palette ONLY (contrasts strongly with blue-only left 1/3 on P04)
    Q1_INK = "#2E2623"
    Q1_SUB = "#6B5E57"
    Q1_A_EC = "#8C525C"
    Q1_A_BG = "#FAF4F5"
    Q1_A_CHIP = "#EFE0E3"
    Q1_NEU_EC = "#CBBBAE"
    Q1_NEU_BG = "#FAF7F3"
    Q1_FROST = "#916244"
    Q1_BRONZE = "#8B6F4E"

    fig = plt.figure(figsize=(7.85, 5.56), facecolor=CREAM_BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=CREAM_BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ── Top Title & Icon Legend Strip (y=92..99) ───────────────────────
    ax.text(2.4, 96.4, "Agentic Workflow 滚动评测管线",
            ha="left", va="center", fontsize=11.4, fontweight="bold", color=Q1_INK)

    legend_specs = [
        (45.2, "Agent 编排", lambda cx, cy: icon_robot(ax, cx, cy, s=1.42, color=Q1_A_EC, fill=Q1_A_CHIP)),
        (59.8, "确定性代码", lambda cx, cy: icon_gear(ax, cx, cy, s=1.22, color=Q1_A_EC, fill=Q1_A_CHIP)),
        (74.8, "参数冻结", lambda cx, cy: icon_snowflake(ax, cx, cy, s=1.18, color=Q1_FROST)),
        (88.0, "报告输出", lambda cx, cy: icon_doc(ax, cx, cy, s=1.14, color=SAGE_EC, fill=SAGE_CHIP)),
    ]
    for lx, lbl, draw_fn in legend_specs:
        ax.add_patch(FancyBboxPatch((lx - 2.1, 94.3), 13.4 if len(lbl) > 4 else 11.4, 4.1,
                                    boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=TOP_BG, ec=BORDER_WARM, lw=0.85, zorder=2))
        draw_fn(lx, 96.35)
        ax.text(lx + 1.8, 96.35, lbl, ha="left", va="center", fontsize=6.35, color=Q1_INK, fontweight="bold", zorder=3)

    # ── Top Data Timeline Card (y=80.6..91.2) ──────────────────────────
    shadow_rbox(ax, 2.4, 80.6, 95.2, 10.6, fc=TOP_BG, ec=BORDER_WARM, lw=1.05, r=1.6)
    bar_x, bar_y, bar_w, bar_h = 4.2, 85.0, 91.6, 4.6
    for off, frac, fc, lbl in [
        (0.0, 0.60, Q1_A_EC, "训练集 60%（9,481 点）"),
        (0.60, 0.20, CARAMEL_EC, "验证集 20%（3,160）"),
        (0.80, 0.20, SAGE_EC, "测试集 20%（3,161）"),
    ]:
        ax.add_patch(FancyBboxPatch(
            (bar_x + bar_w * off + 0.12, bar_y), bar_w * frac - 0.24, bar_h,
            boxstyle="round,pad=0,rounding_size=0.8",
            facecolor=fc, edgecolor="white", linewidth=0.9, zorder=2,
        ))
        ax.text(bar_x + bar_w * (off + frac / 2), bar_y + bar_h / 2, lbl,
                ha="center", va="center", fontsize=7.25, fontweight="bold", color="white", zorder=3)
    ax.text(4.4, 82.6, "可用信息：过去 7 天纯历史功率（672 步 → 次日 96 步），无未来天气预报",
            ha="left", va="center", fontsize=6.65, color=Q1_SUB)
    ax.text(95.6, 82.6, "station00 · 15 min · commit 065315cc",
            ha="right", va="center", fontsize=6.4, color=Q1_SUB)

    # Down arrow from timeline to Module A
    _arrow(ax, 33.5, 80.3, 33.5, 76.6, Q1_A_EC, 1.25)
    # Dashed arrow from timeline to Agent Orchestrator column
    _arrow(ax, 81.8, 80.3, 81.8, 76.6, Q1_BRONZE, 1.1, ls="--")

    # ── LEFT COLUMN (x=2.4..64.0): 3-Stage Pipeline ────────────────────

    # Module A: Train tuning (y=50.5..74.8) — Warm Plum-Rose
    shadow_rbox(ax, 2.4, 50.5, 61.6, 24.3, fc=Q1_A_BG, ec=Q1_A_EC, lw=1.3, r=1.9)
    pill_badge(ax, 4.4, 72.5, 22.8, 4.2, "A. 训练集内调参", ec=Q1_A_EC, fc="white", fs=8.05)
    ax.add_patch(FancyBboxPatch((44.4, 70.5), 17.8, 3.0, boxstyle="round,pad=0,rounding_size=0.85",
                                fc=PEACH_ACTIVE, ec="#DEC2A3", lw=0.8, zorder=2))
    ax.text(53.3, 72.0, "超参搜索活跃区", ha="center", va="center", fontsize=6.05, color=CARAMEL_EC, fontweight="bold", zorder=3)

    # Row M1: SeasonalNaive rollout chain
    ax.text(4.3, 65.4, "M1", ha="left", va="center", fontsize=8.0, fontweight="bold", color=Q1_INK)
    _token_box(ax, 8.6, 62.6, 13.0, 5.6, fc="white", ec=Q1_NEU_EC, lw=0.95)
    icon_doc(ax, 10.7, 65.4, s=1.02, color="#8C7B6E", fill=Q1_NEU_BG)
    ax.text(16.3, 65.4, "基准", ha="center", va="center", fontsize=6.55, fontweight="bold", color=Q1_INK, zorder=4)
    _arrow(ax, 21.8, 65.4, 24.0, 65.4, "#8C7B6E", 1.0)

    _token_box(ax, 24.2, 62.6, 14.8, 5.6, fc="white", ec=Q1_NEU_EC, lw=0.95)
    tx = np.linspace(0, 1, 18)
    ax.plot(25.5 + tx * 4.4, 64.1 + np.sin(np.pi * tx) ** 1.4 * 2.6, color=SAGE_EC, lw=1.2, zorder=4)
    ax.text(34.3, 65.4, "抄昨日", ha="center", va="center", fontsize=6.45, color=Q1_INK, zorder=4)
    _arrow(ax, 39.2, 65.4, 41.4, 65.4, "#8C7B6E", 1.0)

    _token_box(ax, 41.6, 62.6, 20.4, 5.6, fc=Q1_NEU_BG, ec="#D4C6B8", lw=0.95)
    icon_lock(ax, 44.0, 65.4, s=0.98, color="#8C7B6E", fill="#EFEAE4")
    ax.text(53.4, 65.4, "零超参 (fixed)", ha="center", va="center", fontsize=6.4, color=Q1_SUB, fontweight="bold", zorder=4)

    # Row M2: AutoRidge rollout chain (peach highlight band)
    ax.add_patch(FancyBboxPatch((8.0, 54.0), 54.6, 7.2, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=PEACH_ACTIVE, ec="none", alpha=0.88, zorder=1.8))
    ax.text(4.3, 57.6, "M2", ha="left", va="center", fontsize=8.0, fontweight="bold", color=Q1_A_EC)

    _token_box(ax, 8.6, 54.8, 15.8, 5.6, fc="white", ec=Q1_A_EC, lw=1.0)
    icon_gear(ax, 10.9, 57.6, s=1.02, color=Q1_A_EC, fill=Q1_A_CHIP)
    ax.text(17.8, 57.6, "91窗内层CV", ha="center", va="center", fontsize=6.15, fontweight="bold", color=Q1_INK, zorder=4)
    _arrow(ax, 24.6, 57.6, 26.8, 57.6, Q1_A_EC, 1.05)

    _token_box(ax, 27.0, 54.8, 14.4, 5.6, fc="white", ec=CARAMEL_EC, lw=1.0)
    icon_magnifier(ax, 29.2, 57.6, s=0.98, color=CARAMEL_EC)
    ax.text(35.6, 57.6, "3次搜索", ha="center", va="center", fontsize=6.3, fontweight="bold", color=CARAMEL_EC, zorder=4)
    _arrow(ax, 41.6, 57.6, 43.8, 57.6, Q1_A_EC, 1.05)

    _token_box(ax, 44.0, 54.8, 18.0, 5.6, fc=Q1_A_CHIP, ec=Q1_A_EC, lw=1.05)
    icon_lock(ax, 46.0, 57.6, s=0.92, color=Q1_A_EC, fill="white")
    ax.text(54.3, 57.6, "lag=96, α=4.56", ha="center", va="center", fontsize=6.1, fontweight="bold", color=Q1_A_EC, zorder=4)

    ax.text(33.2, 52.1, "仅读取训练段 9,481 点（h=96, step=96），验证/测试不再调参",
            ha="center", va="center", fontsize=6.15, color=Q1_SUB, zorder=3)

    # Arrow A -> B
    _arrow(ax, 33.2, 50.2, 33.2, 46.2, CARAMEL_EC, 1.3)

    # Module B: Validation selection (y=25.8..44.2) — Warm Caramel
    shadow_rbox(ax, 2.4, 25.8, 61.6, 18.4, fc=CARAMEL_BG, ec=CARAMEL_EC, lw=1.3, r=1.9)
    pill_badge(ax, 4.4, 42.1, 25.4, 4.2, "B. 验证集误差选型", ec=CARAMEL_EC, fc="white", fs=8.05)
    ax.text(62.2, 41.8, "冻结超参 · MAE 排序", ha="right", va="center", fontsize=6.25, fontweight="bold", color=CARAMEL_EC)

    # Left scale comparison card
    _token_box(ax, 4.4, 27.8, 20.6, 12.2, fc="white", ec="#DEC4AA", lw=1.0)
    icon_scale(ax, 14.7, 36.2, s=2.05, color=CARAMEL_EC)
    ax.text(14.7, 31.6, "32 滚动窗对比", ha="center", va="center", fontsize=6.85, fontweight="bold", color=Q1_INK, zorder=4)
    ax.text(14.7, 29.3, "仅更新历史输入", ha="center", va="center", fontsize=5.95, color=Q1_SUB, zorder=4)

    _arrow(ax, 25.3, 33.9, 27.4, 33.9, CARAMEL_EC, 1.1)

    # Right leaderboard card
    _token_box(ax, 27.6, 27.8, 34.4, 12.2, fc="white", ec=CARAMEL_EC, lw=1.05)
    _token_box(ax, 28.8, 34.2, 32.0, 4.7, fc=SAGE_CHIP, ec=SAGE_EC, lw=1.0, zorder=4)
    icon_check(ax, 30.8, 36.55, s=0.90, color=SAGE_EC, fill="white", zorder=5)
    ax.text(32.8, 36.55, "AutoRidge", ha="left", va="center", fontsize=6.85, fontweight="bold", color=SAGE_EC, zorder=5)
    ax.text(53.0, 36.55, "MAE 0.4993", ha="right", va="center", fontsize=6.6, fontweight="bold", color=Q1_INK, zorder=5)
    icon_trophy(ax, 56.0, 36.55, s=1.02, color=CARAMEL_EC, zorder=5)
    ax.text(59.0, 36.55, "#1", ha="center", va="center", fontsize=6.3, fontweight="bold", color=CARAMEL_EC, zorder=5)

    _token_box(ax, 28.8, 28.8, 32.0, 4.6, fc="#FAF8F5", ec="#DDD3C7", lw=0.9, zorder=4)
    ax.text(32.8, 31.1, "SeasonalNaive", ha="left", va="center", fontsize=6.6, color=Q1_SUB, zorder=5)
    ax.text(53.0, 31.1, "MAE 0.5082", ha="right", va="center", fontsize=6.4, color=Q1_SUB, zorder=5)
    ax.text(58.0, 31.1, "#2", ha="center", va="center", fontsize=6.2, color=Q1_SUB, zorder=5)

    # Arrow B -> C
    _arrow(ax, 33.2, 25.5, 33.2, 21.5, SAGE_EC, 1.3)

    # Module C: Frozen Test Evaluation (y=3.2..19.5) — Warm Sage
    shadow_rbox(ax, 2.4, 3.2, 61.6, 16.3, fc=SAGE_BG, ec=SAGE_EC, lw=1.3, r=1.9)
    pill_badge(ax, 4.4, 17.4, 25.4, 4.2, "C. 测试集冻结评估", ec=SAGE_EC, fc="white", fs=8.05)
    icon_snowflake(ax, 60.8, 17.3, s=1.14, color=Q1_FROST)

    c_steps = [
        (4.4, 17.6, "重拟合一次", "训+验历史", lambda cx, cy: icon_gear(ax, cx, cy, s=1.22, color=Q1_A_EC, fill=Q1_A_CHIP)),
        (24.4, 17.6, "权重彻底冻结", "不再更新参数", lambda cx, cy: icon_snowflake(ax, cx, cy, s=1.18, color=Q1_FROST)),
        (44.4, 17.6, "滚动测试 32 窗", "0.3504 (−6%)", lambda cx, cy: icon_check(ax, cx, cy, s=1.12, color=SAGE_EC)),
    ]
    for si, (sx, sw, st, ss, dfn) in enumerate(c_steps):
        sfc = SAGE_CHIP if si == 2 else "white"
        sec = SAGE_EC if si == 2 else "#B4CABB"
        _token_box(ax, sx, 5.2, sw, 10.6, fc=sfc, ec=sec, lw=1.0)
        dfn(sx + sw / 2, 13.0)
        ax.text(sx + sw / 2, 9.2, st, ha="center", va="center", fontsize=6.75, fontweight="bold",
                color=SAGE_EC if si == 2 else Q1_INK, zorder=4)
        ax.text(sx + sw / 2, 6.7, ss, ha="center", va="center", fontsize=6.05, color=Q1_SUB, zorder=4)
        if si < 2:
            _arrow(ax, sx + sw + 0.3, 10.5, c_steps[si + 1][0] - 0.3, 10.5, SAGE_EC, 1.1)

    # ── RIGHT VERTICAL COLUMN (x=66.4..97.6): Agent Pool & Report ────
    shadow_rbox(ax, 66.4, 3.2, 31.2, 71.6, fc=SAND_BG, ec="#C9B9A5", lw=1.25, r=2.0)
    pill_badge(ax, 68.4, 72.5, 27.2, 4.2, "D. Agent 调度与资产库", ec=Q1_BRONZE, fc="white", fs=7.75)

    # Top Agent Orchestrator box
    _token_box(ax, 68.6, 56.4, 26.8, 13.8, fc="white", ec=Q1_A_EC, lw=1.05)
    icon_robot(ax, 73.6, 65.4, s=2.15, color=Q1_A_EC, fill=Q1_A_CHIP)
    ax.text(85.8, 66.6, "Agent 调度器", ha="center", va="center", fontsize=7.5, fontweight="bold", color=Q1_INK, zorder=4)
    ax.text(85.8, 63.4, "LLM 仅编排调用", ha="center", va="center", fontsize=6.1, color=Q1_SUB, zorder=4)
    ax.add_patch(FancyBboxPatch((70.2, 57.6), 23.6, 3.4, boxstyle="round,pad=0,rounding_size=0.9",
                                fc=CORAL_BG, ec=CORAL, lw=0.85, zorder=4))
    ax.text(82.0, 59.3, "不干预数值计算与模型排名", ha="center", va="center", fontsize=6.15, fontweight="bold", color=CORAL, zorder=5)

    # Dashed orchestration connectors to A, B, C
    _arrow(ax, 66.5, 62.6, 63.8, 62.6, Q1_A_EC, 1.15, ls="--")
    _arrow(ax, 66.5, 35.0, 63.8, 35.0, CARAMEL_EC, 1.15, ls="--")
    _arrow(ax, 66.5, 11.4, 63.8, 11.4, SAGE_EC, 1.15, ls="--")

    # Middle Asset Pool (3 stacked document cards)
    ax.text(82.0, 53.6, "模型资产池（Artifact Pool）", ha="center", va="center",
            fontsize=6.95, fontweight="bold", color="#7A6248")
    pool_cards = [
        (46.2, "CFG", "lag=96, α=4.562", Q1_A_EC, Q1_A_CHIP),
        (39.4, "VAL", "#1 MAE 0.4993", CARAMEL_EC, CARAMEL_CHIP),
        (32.6, "WGT", "Frozen · 32 窗", SAGE_EC, SAGE_CHIP),
    ]
    for py, tag, desc, ec, fc in pool_cards:
        _token_box(ax, 68.6, py, 26.8, 5.6, fc="white", ec=ec, lw=0.95)
        icon_doc(ax, 71.2, py + 2.8, s=1.12, color=ec, fill=fc)
        ax.text(74.0, py + 2.8, tag, ha="left", va="center", fontsize=6.4, fontweight="bold", color=ec, zorder=4)
        ax.text(93.8, py + 2.8, desc, ha="right", va="center", fontsize=6.05, color=Q1_INK, zorder=4)

    # Bottom Real Data Mini-Thumbnail (May 14 actual vs Ridge vs Naive — warm non-blue curves!)
    ax.text(82.0, 29.8, "自动输出：实测曲线对比图", ha="center", va="center",
            fontsize=6.75, fontweight="bold", color=SAGE_EC)
    _token_box(ax, 68.6, 5.4, 26.8, 22.8, fc="white", ec="#B4CABB", lw=1.0)

    sw_csv = ROOT / "q1_q2_pvod" / "tables" / "q1" / "single_window.csv"
    sw = pd.read_csv(sw_csv)
    mini = fig.add_axes([0.702, 0.118, 0.236, 0.145], facecolor="#FCFBF9")
    xx = np.arange(len(sw))
    mini.plot(xx, sw["y"], color="#3B2D26", lw=1.35, label="实测")
    mini.plot(xx, sw["SeasonalNaive"], color="#9A8B7E", lw=1.0, ls="--", label="Naive")
    mini.plot(xx, sw["AutoRidge"], color="#C25134", lw=1.2, label="Ridge")
    mini.set_xticks([])
    mini.set_yticks([])
    mini.set_xlim(12, 72)
    mini.set_ylim(-0.15, 5.1)
    for sp in ("top", "right"):
        mini.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        mini.spines[sp].set_color("#D6C9B8")
        mini.spines[sp].set_linewidth(0.75)
    mini.legend(loc="upper right", fontsize=5.3, frameon=False, handlelength=1.1, labelspacing=0.18)

    # Mini footer badge under thumbnail
    icon_doc(ax, 72.2, 8.2, s=0.98, color=SAGE_EC, fill=SAGE_CHIP)
    ax.text(83.8, 8.2, "May 14 · Ridge MAE 0.339", ha="center", va="center",
            fontweight="bold", fontsize=5.9, color=SAGE_EC, zorder=4)

    fig.savefig(OUT / "fig_u_q1_workflow.png", dpi=300, facecolor=CREAM_BG, bbox_inches=None, pad_inches=0)
    plt.close(fig)


def make_q3_model() -> None:
    # Warm non-blue palette ONLY (contrasts strongly with blue-only left 1/3 on P11)
    Q3_INK = "#2E2623"
    Q3_SUB = "#6B5E57"
    Q3_A_EC = "#8C525C"
    Q3_A_BG = "#FAF4F5"
    Q3_A_CHIP = "#EFE0E3"
    Q3_TAUPE = "#8C7B6E"
    Q3_TAUPE_BG = "#F3ECE4"
    Q3_FROST = "#916244"

    fig = plt.figure(figsize=(7.85, 5.56), facecolor=CREAM_BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=CREAM_BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ── Top Title & Icon Legend Strip ──────────────────────────────────
    ax.text(2.4, 96.4, "第三题：物理先验 + 三态 HMM 生成管线",
            ha="left", va="center", fontsize=11.0, fontweight="bold", color=Q3_INK)
    q3_legend = [
        (45.8, "物理映射", lambda cx, cy: icon_solar(ax, cx, cy, s=1.12, color=SAGE_EC, fill=SAGE_CHIP)),
        (60.0, "三态HMM", lambda cx, cy: icon_partly_cloudy(ax, cx, cy, s=1.02, cloud_color=Q3_A_EC, cloud_fill=Q3_A_CHIP)),
        (74.6, "单参平滑", lambda cx, cy: icon_slider(ax, cx, cy, s=1.08, color=SAGE_EC, fill=SAGE_CHIP)),
        (88.4, "防泄漏", lambda cx, cy: icon_lock(ax, cx, cy, s=1.02, color=CORAL, fill=CORAL_BG)),
    ]
    for lx, lbl, dfn in q3_legend:
        ax.add_patch(FancyBboxPatch((lx - 2.1, 94.3), 12.8 if len(lbl) > 3 else 10.8, 4.1,
                                    boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=TOP_BG, ec=BORDER_WARM, lw=0.85, zorder=2))
        dfn(lx, 96.35)
        ax.text(lx + 1.8, 96.35, lbl, ha="left", va="center", fontsize=6.35, color=Q3_INK, fontweight="bold", zorder=3)

    # ── Module ①: Causal Input & 4-D Features (y=67.2..91.2) — Warm Plum-Rose
    shadow_rbox(ax, 2.4, 67.2, 95.2, 24.0, fc=Q3_A_BG, ec=Q3_A_EC, lw=1.3, r=2.0)
    pill_badge(ax, 4.4, 88.9, 30.8, 4.2, "① 因果输入与物理去周期", ec=Q3_A_EC, fc="white", fs=8.0)
    icon_lock(ax, 74.8, 88.8, s=1.02, color=CORAL, fill=CORAL_BG)
    ax.text(76.8, 88.8, "预测日实测严格屏蔽", ha="left", va="center", fontsize=6.5, fontweight="bold", color=CORAL)

    # Left mini 7-day + forecast wave box
    _token_box(ax, 4.4, 69.6, 37.6, 16.5, fc="white", ec="#D5C0C3", lw=1.0)
    hx = np.linspace(0, 1, 56)
    hy = np.clip(np.sin(np.pi * (hx * 7 % 1)) ** 1.4 * np.repeat([0.9, 0.85, 0.5, 0.3, 0.4, 0.7, 0.8], 8), 0, 1)
    ax.plot(6.0 + hx * 24.6, 72.5 + hy * 8.2, color=Q3_A_EC, lw=1.35, zorder=4)
    fx = np.linspace(0, 1, 14)
    ax.plot(31.2 + fx * 9.0, 72.5 + np.sin(np.pi * fx) ** 1.3 * 0.74 * 8.2, color=CARAMEL_EC, lw=1.5, ls="--", zorder=4)
    ax.plot([30.9, 30.9], [71.8, 83.2], color=CORAL, lw=1.05, ls=":", zorder=4)
    ax.text(18.3, 84.0, "过去 7 天历史观测", ha="center", va="center", fontsize=7.15, color=Q3_INK, fontweight="bold", zorder=4)
    ax.text(35.8, 84.0, "次日预报", ha="center", va="center", fontsize=7.0, color=CARAMEL_EC, fontweight="bold", zorder=4)
    ax.text(18.3, 71.0, "第 d−7 至 d−1 天", ha="center", va="center", fontsize=6.3, color=Q3_SUB, zorder=4)
    ax.text(35.8, 71.0, "实测不可见", ha="center", va="center", fontsize=6.3, color=CORAL, zorder=4)

    _arrow(ax, 42.4, 77.8, 45.6, 77.8, Q3_A_EC, 1.2)

    # Right physics + 4 feature token pills
    _token_box(ax, 46.0, 69.6, 49.4, 16.5, fc="white", ec=Q3_A_EC, lw=1.05)
    icon_solar(ax, 50.8, 82.0, s=1.78, color=SAGE_EC, fill=SAGE_CHIP)
    ax.text(72.6, 83.2, "三参数物理映射 + 晴空去周期", ha="center", va="center", fontsize=7.8, fontweight="bold", color=Q3_INK, zorder=4)
    ax.text(72.6, 80.1, "误差仅 0.307%（优于 5 折树模型）· 剥离昼夜季节", ha="center", va="center", fontsize=6.4, color=Q3_SUB, zorder=4)

    feat_pills = [
        (47.8, "日均实", Q3_A_CHIP, Q3_A_EC),
        (59.6, "波动实", Q3_A_CHIP, Q3_A_EC),
        (71.4, "日均报", CARAMEL_CHIP, CARAMEL_EC),
        (83.2, "波动报", CARAMEL_CHIP, CARAMEL_EC),
    ]
    for fx0, flbl, ffc, fec in feat_pills:
        _token_box(ax, fx0, 71.0, 10.6, 4.3, fc=ffc, ec=fec, lw=0.95, zorder=4)
        ax.text(fx0 + 5.3, 73.15, flbl, ha="center", va="center", fontsize=6.65, fontweight="bold", color=fec, zorder=5)
    ax.text(70.7, 77.2, "构造 4 维日级特征向量", ha="center", va="center", fontsize=6.35, color=Q3_A_EC, fontweight="bold", zorder=4)

    _arrow(ax, 50.0, 66.9, 50.0, 63.0, CARAMEL_EC, 1.3)

    # ── Module ②: Standardized 3-state HMM (y=29.2..61.0) — Warm Caramel
    shadow_rbox(ax, 2.4, 29.2, 95.2, 31.8, fc=CARAMEL_BG, ec=CARAMEL_EC, lw=1.3, r=2.0)
    pill_badge(ax, 4.4, 58.7, 34.4, 4.2, "② 标准化三态 HMM 前向推断", ec=CARAMEL_EC, fc="white", fs=8.0)
    ax.text(95.4, 58.5, "EM 无监督学习 · 三站共享转移", ha="right", va="center", fontsize=6.5, fontweight="bold", color=CARAMEL_EC)

    # Left: Weather-pictogram HMM transition graph
    _token_box(ax, 4.4, 31.6, 51.0, 24.4, fc="white", ec="#DEC4AA", lw=1.0)
    ax.text(29.9, 54.0, "隐天气状态转移矩阵（对角停留率均 ≥ 0.64）", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=Q3_INK, zorder=4)

    nodes = [
        (13.2, 43.0, "阴天", "0.30", Q3_TAUPE, Q3_TAUPE_BG, "0.756", lambda cx, cy: icon_cloud(ax, cx, cy, s=1.25, color=Q3_TAUPE, fill="#EAE2D8")),
        (29.9, 43.0, "多云", "0.64", Q3_A_EC, Q3_A_CHIP, "0.646", lambda cx, cy: icon_partly_cloudy(ax, cx, cy, s=1.25, cloud_color=Q3_A_EC, cloud_fill="#F7ECEE")),
        (46.6, 43.0, "晴天", "0.91", SAGE_EC, SAGE_CHIP, "0.779", lambda cx, cy: icon_sun(ax, cx, cy, s=1.20)),
    ]
    for nx, ny, nname, nmu, ec, fc, stay, draw_w in nodes:
        ax.add_patch(Ellipse((nx, ny), 10.2, 11.4, facecolor=fc, edgecolor=ec, lw=1.4, zorder=3))
        draw_w(nx, ny + 2.2)
        ax.text(nx, ny - 1.2, nname, ha="center", va="center", fontsize=7.05, fontweight="bold", color=Q3_INK, zorder=4)
        ax.text(nx, ny - 3.6, f"μ={nmu}", ha="center", va="center", fontsize=5.95, color=Q3_SUB, zorder=4)
        ax.add_patch(FancyArrowPatch((nx - 1.9, ny + 5.4), (nx + 1.9, ny + 5.4),
                                     arrowstyle="-|>,head_length=2.8,head_width=1.7",
                                     connectionstyle="arc3,rad=-0.85", color=ec, lw=1.1, zorder=4))
        ax.text(nx, ny + 8.7, stay, ha="center", va="center", fontsize=6.45, fontweight="bold", color=ec, zorder=4)

    _arrow(ax, 18.5, 44.3, 24.6, 44.3, Q3_SUB, 1.0, rad=-0.22)
    ax.text(21.55, 46.8, "0.20", ha="center", va="center", fontsize=6.05, color=Q3_SUB)
    _arrow(ax, 24.6, 41.7, 18.5, 41.7, Q3_SUB, 1.0, rad=-0.22)
    ax.text(21.55, 39.2, "0.19", ha="center", va="center", fontsize=6.05, color=Q3_SUB)
    _arrow(ax, 35.2, 44.3, 41.3, 44.3, Q3_SUB, 1.0, rad=-0.22)
    ax.text(38.25, 46.8, "0.16", ha="center", va="center", fontsize=6.05, color=Q3_SUB)
    _arrow(ax, 41.3, 41.7, 35.2, 41.7, Q3_SUB, 1.0, rad=-0.22)
    ax.text(38.25, 39.2, "0.17", ha="center", va="center", fontsize=6.05, color=Q3_SUB)

    # Bottom z-score standardization badge (warm plum)
    _token_box(ax, 7.0, 32.5, 45.8, 3.4, fc=Q3_A_BG, ec=Q3_A_EC, lw=0.85, zorder=4)
    icon_scale(ax, 9.8, 34.2, s=1.02, color=Q3_A_EC, zorder=5)
    ax.text(31.2, 34.2, "折内 z-score 标准化 → 防止方差差百倍压扁波动特征", ha="center", va="center",
            fontsize=6.15, fontweight="bold", color=Q3_A_EC, zorder=5)

    _arrow(ax, 55.8, 43.8, 58.6, 43.8, CARAMEL_EC, 1.2)

    # Right: Gaussian mixture posterior median card
    _token_box(ax, 59.0, 31.6, 36.4, 24.4, fc="white", ec=CARAMEL_EC, lw=1.1)
    ax.text(77.2, 54.0, "7 步前向滤波 + 预报似然 → 后验中位数", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=Q3_INK, zorder=4)
    kx = np.linspace(0.05, 1.05, 140)
    g0 = 0.25 * np.exp(-0.5 * ((kx - 0.30) / 0.08) ** 2)
    g1 = 0.48 * np.exp(-0.5 * ((kx - 0.63) / 0.09) ** 2)
    g2 = 0.30 * np.exp(-0.5 * ((kx - 0.91) / 0.06) ** 2)
    gsum = g0 + g1 + g2
    px = 61.8 + (kx - 0.05) * 30.8
    ax.fill_between(px, 38.8, 38.8 + gsum * 18.8, color=CARAMEL_CHIP, alpha=0.84, zorder=3)
    ax.plot(px, 38.8 + g0 * 18.8, color=Q3_TAUPE, lw=0.95, ls=":", zorder=3)
    ax.plot(px, 38.8 + g1 * 18.8, color=Q3_A_EC, lw=0.95, ls=":", zorder=3)
    ax.plot(px, 38.8 + g2 * 18.8, color=SAGE_EC, lw=0.95, ls=":", zorder=3)
    ax.plot(px, 38.8 + gsum * 18.8, color=Q3_INK, lw=1.5, zorder=4)
    ax.plot([61.8, 92.8], [38.8, 38.8], color="#B5A698", lw=0.95, zorder=3)
    med_x = 61.8 + (0.66 - 0.05) * 30.8
    ax.plot([med_x, med_x], [38.8, 50.8], color=CORAL, lw=1.5, ls="--", zorder=5)
    ax.text(med_x + 0.95, 50.0, "中位数", ha="left", va="center", fontsize=6.6, color=CORAL, fontweight="bold", zorder=5)

    # Bottom two crisp badges
    _token_box(ax, 61.0, 33.0, 15.6, 3.8, fc=CORAL_BG, ec=CORAL, lw=0.85, zorder=4)
    ax.text(68.8, 34.9, "MAE → 条件中位数", ha="center", va="center", fontsize=6.05, fontweight="bold", color=CORAL, zorder=5)
    _token_box(ax, 77.8, 33.0, 15.6, 3.8, fc=SAGE_CHIP, ec=SAGE_EC, lw=0.85, zorder=4)
    icon_snowflake(ax, 79.8, 34.9, s=0.82, color=Q3_FROST, zorder=5)
    ax.text(86.8, 34.9, "仅前向无泄漏", ha="center", va="center", fontsize=6.0, fontweight="bold", color=SAGE_EC, zorder=5)

    _arrow(ax, 50.0, 28.9, 50.0, 25.0, SAGE_EC, 1.3)

    # ── Module ③: Smoothing & Physical Output (y=2.4..23.0) — Warm Sage
    shadow_rbox(ax, 2.4, 2.4, 95.2, 20.6, fc=SAGE_BG, ec=SAGE_EC, lw=1.3, r=2.0)
    pill_badge(ax, 4.4, 20.8, 30.8, 4.2, "③ 单参数平滑与物理输出", ec=SAGE_EC, fc="white", fs=8.0)
    ax.text(95.4, 20.6, "全样本统一算法 · 仅 1 个权重 α", ha="right", va="center", fontsize=6.5, fontweight="bold", color=SAGE_EC)

    # Left smoothing blend card with slider icon
    _token_box(ax, 4.4, 4.8, 36.2, 13.9, fc="white", ec="#B4CABB", lw=1.0)
    icon_slider(ax, 8.2, 16.0, s=1.3, color=SAGE_EC, fill=SAGE_CHIP)
    ax.text(24.6, 16.0, "α·比例缩放 + (1−α)·平滑曲线", ha="center", va="center", fontsize=6.9, fontweight="bold", color=Q3_INK, zorder=4)
    tx = np.linspace(0, 1, 60)
    gs = np.sin(np.pi * tx) ** 1.25 * 0.72
    gl = gs * (1 + 0.22 * np.sin(9 * tx))
    gb = 0.85 * gl + 0.15 * gs
    ax.plot(6.8 + tx * 31.4, 7.2 + gs * 6.8, color="#A8998B", lw=1.15, ls="--", zorder=3)
    ax.plot(6.8 + tx * 31.4, 7.2 + gl * 6.8, color=Q3_A_EC, lw=1.2, alpha=0.88, zorder=3)
    ax.plot(6.8 + tx * 31.4, 7.2 + gb * 6.8, color=SAGE_EC, lw=1.75, zorder=4)
    ax.text(22.5, 5.9, "紫:保留细节   灰虚:平滑   绿:融合输出", ha="center", va="center", fontsize=6.1, color=Q3_SUB, zorder=4)

    _arrow(ax, 41.0, 11.75, 44.2, 11.75, SAGE_EC, 1.2)

    # Middle physics conversion card
    _token_box(ax, 44.6, 4.8, 24.4, 13.9, fc="white", ec=SAGE_EC, lw=1.05)
    icon_solar(ax, 56.8, 15.0, s=1.72, color=SAGE_EC, fill=SAGE_CHIP)
    ax.text(56.8, 10.6, "物理公式转换", ha="center", va="center", fontsize=7.8, fontweight="bold", color=SAGE_EC, zorder=4)
    ax.text(56.8, 7.4, "结合次日预报温度 → MW", ha="center", va="center", fontsize=6.3, color=Q3_SUB, zorder=4)

    _arrow(ax, 69.4, 11.75, 72.6, 11.75, SAGE_EC, 1.2)

    # Right output card with check & moon icons
    _token_box(ax, 73.0, 4.8, 22.4, 13.9, fc=SAGE_CHIP, ec=SAGE_EC, lw=1.15)
    icon_check(ax, 79.6, 15.0, s=1.22, color=SAGE_EC, fill="white")
    icon_moon(ax, 88.2, 15.0, s=1.18, color=Q3_A_EC, fill=Q3_A_CHIP, bg_cut=SAGE_CHIP)
    ax.text(84.2, 10.6, "输出 96 点功率", ha="center", va="center", fontsize=7.75, fontweight="bold", color=SAGE_EC, zorder=4)
    ax.text(84.2, 7.4, "[0, 装机容量] · 夜间=0", ha="center", va="center", fontsize=6.35, color=Q3_INK, zorder=4)

    fig.savefig(OUT / "fig_u_q3_model.png", dpi=300, facecolor=CREAM_BG, bbox_inches=None, pad_inches=0)
    plt.close(fig)


if __name__ == "__main__":
    make_q1_workflow()
    make_q3_model()
    print("OK: generated MAS-style fig_u_q1_workflow.png and fig_u_q3_model.png")
