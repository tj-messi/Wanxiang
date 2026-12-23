#!/usr/bin/env python3
"""Generate unified warm cream (ZERO-BLUE) 300 DPI hero charts & Q2 pipeline for P05, P07, P08, P10, P12, P13, P14.

Visual grammar (extended from P04):
  - Left 1/3..41% structure zones: calm Tongji Blue monochrome
  - Right 59%..67% hero visual zones: warm cream canvas (#FFFDF9) with STRICTLY non-blue accents:
      Espresso #3B2D26 | Plum-Rose #8C525C | Caramel #B8733E | Sage #4E7D5E | Terracotta #C25134 | Taupe #A8998B
Reads 100% verified numbers from q1_q2_pvod/tables/ and q3_agy/*.json. ZERO reads of train.csv.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

SL = Path(__file__).resolve().parent
ROOT = SL.parent
PV = ROOT / "q1_q2_pvod" / "tables"
Q3 = ROOT / "q3_agy"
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
    icon_scale,
    icon_snowflake,
    icon_sun,
    pill_badge,
    shadow_rbox,
)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "savefig.bbox": "standard",
    "savefig.pad_inches": 0.0,
})

# Shared warm cream non-blue palette
CREAM = "#FFFDF9"
TOP_BG = "#FAF4EA"
BORDER_WARM = "#D6C9B8"
INK = "#2E2623"
SUB = "#6B5E57"
GRID = "#EDE5DA"
SPINE = "#CFC1B2"

ESPRESSO = "#3B2D26"
PLUM = "#8C525C"
PLUM_BG = "#FAF4F5"
PLUM_CHIP = "#EFE0E3"

CARAMEL = "#B8733E"
CARAMEL_BG = "#FCF6EF"
CARAMEL_CHIP = "#F3E4D3"
OCHRE = "#C9924A"

SAGE = "#4E7D5E"
SAGE_BG = "#F2F7F3"
SAGE_CHIP = "#DFECE3"

TERRA = "#C25134"
TERRA_BG = "#FAECE8"

TAUPE = "#A8998B"
TAUPE_LIGHT = "#EAE2D8"

WARM_HEAT_CMAP = LinearSegmentedColormap.from_list(
    "warm_caramel", ["#FFFDF9", "#F5E4D0", "#D99B66", "#B35D3C", "#7A342B"]
)


def _style_axes(ax, grid_axis="y"):
    ax.set_facecolor("#FCFBF9")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(SPINE)
        ax.spines[sp].set_linewidth(0.85)
    ax.tick_params(colors=SUB, length=3, width=0.75)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)


def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, dpi=300, facecolor=CREAM, bbox_inches=None, pad_inches=0)
    plt.close(fig)


def _arrow(ax, x1, y1, x2, y2, color=SUB, lw=1.2, zorder=5):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=3.3,head_width=2.0",
        color=color, lw=lw, mutation_scale=1.0, zorder=zorder,
    ))


# 1. P05: fig_p4_q1_curve.png (7.85 x 5.48 in) — Hero May 14 test window
def make_p5_q1_curve() -> None:
    df = pd.read_csv(PV / "q1" / "single_window.csv")
    df["ds"] = pd.to_datetime(df["ds"])
    t_idx = np.arange(len(df))
    ticks = np.linspace(0, len(df) - 1, 7).astype(int)
    labels = [df["ds"].iloc[i].strftime("%m-%d\n%H:%M") for i in ticks]
    mae_r = float(np.mean(np.abs(df["AutoRidge"] - df["y"])))
    mae_n = float(np.mean(np.abs(df["SeasonalNaive"] - df["y"])))

    fig = plt.figure(figsize=(7.85, 5.48), facecolor=CREAM)
    bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=CREAM)
    bg.set_xlim(0, 100); bg.set_ylim(0, 100); bg.axis("off")
    bg.text(3.2, 95.0, "代表性测试窗：2019-05-13 17:45 起 96 步（每 15 分钟）",
            ha="left", va="center", fontsize=11.0, fontweight="bold", color=INK)
    bg.add_patch(FancyBboxPatch((64.5, 91.6), 32.3, 6.4, boxstyle="round,pad=0,rounding_size=1.4",
                                fc=SAGE_CHIP, ec=SAGE, lw=0.95))
    bg.text(80.65, 94.8, f"单窗 MAE: {mae_r:.3f} vs {mae_n:.3f}",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=SAGE)

    ax = fig.add_axes([0.09, 0.145, 0.875, 0.72])
    _style_axes(ax, grid_axis="both")
    ax.fill_between(t_idx, df["AutoRidge"], df["SeasonalNaive"],
                    where=(df["SeasonalNaive"] > df["AutoRidge"]) & (df["y"] < df["SeasonalNaive"]),
                    color=CARAMEL_CHIP, alpha=0.65, label="岭回归消除的过估区", zorder=1)
    ax.plot(t_idx, df["SeasonalNaive"], color=SAGE, lw=2.0, ls="--", label="SeasonalNaive（昨日重放）", zorder=3)
    ax.plot(t_idx, df["AutoRidge"], color=TERRA, lw=2.3, label="AutoRidge（岭回归，冠军）", zorder=4)
    ax.plot(t_idx, df["y"], color=ESPRESSO, lw=2.45, label="实测功率", zorder=5)

    # Peak annotation
    peak_i = int(np.argmax(df["SeasonalNaive"].to_numpy()))
    ax.annotate("昨日重放午间高估\n岭回归更贴合实测",
                xy=(peak_i + 1, float(df["SeasonalNaive"].iloc[peak_i + 1])),
                xytext=(peak_i + 20, 4.15),
                fontsize=8.2, fontweight="bold", color=CARAMEL,
                bbox=dict(boxstyle="round,pad=0.35", fc=CARAMEL_BG, ec=CARAMEL, lw=0.85),
                arrowprops=dict(arrowstyle="-|>", color=CARAMEL, lw=1.15, connectionstyle="arc3,rad=0.14"))

    ax.set_xticks(ticks, labels, fontsize=8.6, color=SUB)
    ax.set_ylabel("功率（原单位）", fontsize=10.0, fontweight="bold", color=INK)
    ax.set_xlim(0, len(df) - 1)
    ax.set_ylim(-0.18, 6.05)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), fontsize=7.9, frameon=True, facecolor="white",
              edgecolor=BORDER_WARM, framealpha=0.96, ncol=4, columnspacing=0.9, handlelength=1.4)
    bg.text(50.0, 4.2, "32 个冻结测试窗汇总：AutoRidge MAE 0.3504 vs SeasonalNaive 0.3727（平均降低 6.0%）",
            ha="center", va="center", fontsize=8.3, color=SUB, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.32", fc=TOP_BG, ec=BORDER_WARM, lw=0.75))
    _save(fig, "fig_p4_q1_curve.png")


# 2. P07: fig_u_q2_pipeline.png (7.74 x 5.56 in) — Warm non-blue MAS-style Q2 workflow
def make_q2_pipeline() -> None:
    fig = plt.figure(figsize=(7.74, 5.56), facecolor=CREAM)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=CREAM)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    ax.text(2.4, 96.2, "第二题：统一评测与天气分层回溯流程",
            ha="left", va="center", fontsize=11.0, fontweight="bold", color=INK)
    legends = [
        (49.5, "冻结窗口", lambda cx, cy: icon_snowflake(ax, cx, cy, s=1.12, color="#916244")),
        (64.5, "训练阈值", lambda cx, cy: icon_scale(ax, cx, cy, s=1.15, color=CARAMEL)),
        (79.5, "回溯诊断", lambda cx, cy: icon_magnifier(ax, cx, cy, s=1.08, color=TERRA)),
    ]
    for lx, lbl, dfn in legends:
        ax.add_patch(FancyBboxPatch((lx - 2.2, 94.1), 13.0, 4.1,
                                    boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=TOP_BG, ec=BORDER_WARM, lw=0.85, zorder=2))
        dfn(lx, 96.15)
        ax.text(lx + 1.9, 96.15, lbl, ha="left", va="center", fontsize=6.4, color=INK, fontweight="bold", zorder=3)

    # Module ①: Reuse frozen windows + 3 methods (y=70.0..91.2)
    shadow_rbox(ax, 2.4, 70.0, 95.2, 21.2, fc=PLUM_BG, ec=PLUM, lw=1.3, r=2.0)
    pill_badge(ax, 4.4, 88.9, 34.0, 4.2, "① 复用 32 冻结测试窗 · 3 方法对比", ec=PLUM, fc="white", fs=7.8)
    ax.text(95.4, 88.8, "严守同一切分与时间点", ha="right", va="center", fontsize=6.4, fontweight="bold", color=PLUM)

    m_cards = [
        (5.0, 27.6, "SeasonalNaive", "持续性基准 · 复制前一日", "零超参 (fixed)", TAUPE_LIGHT, TAUPE, icon_doc),
        (36.2, 27.6, "AutoRidge", "L2 正则线性加权平滑", "Q1 冠军 · 冻结权重", SAGE_CHIP, SAGE, icon_gear),
        (67.4, 27.6, "AutoLGBM", "梯度提升树（新增第 3 方法）", "默认 3 次搜索 · 无非负约束", TERRA_BG, TERRA, icon_magnifier),
    ]
    for mx, mw, mt, ms, mtag, mfc, mec, ifn in m_cards:
        shadow_rbox(ax, mx, 72.6, mw, 13.6, fc="white", ec=mec, lw=1.0, r=1.4, shadow_dx=0.25, shadow_dy=-0.3)
        ifn(ax, mx + 3.4, 82.0, s=1.2, color=mec)
        ax.text(mx + mw / 2 + 1.4, 82.0, mt, ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK)
        ax.text(mx + mw / 2, 78.0, ms, ha="center", va="center", fontsize=6.25, color=SUB)
        ax.add_patch(FancyBboxPatch((mx + 2.6, 73.7), mw - 5.2, 2.8, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=mfc, ec="none"))
        ax.text(mx + mw / 2, 75.1, mtag, ha="center", va="center", fontsize=5.8, fontweight="bold", color=mec)

    _arrow(ax, 50.0, 69.6, 50.0, 65.8, CARAMEL, 1.35)

    # Module ②: Split threshold from train set (y=41.5..63.8)
    shadow_rbox(ax, 2.4, 41.5, 95.2, 22.3, fc=CARAMEL_BG, ec=CARAMEL, lw=1.3, r=2.0)
    pill_badge(ax, 4.4, 61.5, 36.2, 4.2, "② 训练集定阈值 · 事后划分 2 种天气场景", ec=CARAMEL, fc="white", fs=7.7)
    icon_lock(ax, 72.8, 61.5, s=1.0, color=PLUM, fill=PLUM_CHIP)
    ax.text(74.8, 61.5, "天气预报绝不输入模型", ha="left", va="center", fontsize=6.4, fontweight="bold", color=PLUM)

    # Left: Schematic bar chart of train daily diffs -> median 709.28
    shadow_rbox(ax, 4.8, 44.0, 44.0, 15.2, fc="white", ec="#DEC4AA", lw=1.0, r=1.4, shadow_dx=0.2, shadow_dy=-0.25)
    ax.text(26.8, 57.6, "训练集 97 个相邻日预报光照差分布", ha="center", va="center", fontsize=6.7, fontweight="bold", color=INK)
    bx = np.linspace(8.2, 44.0, 11)
    bh = np.array([2.2, 4.5, 6.2, 7.6, 8.2, 6.8, 5.2, 3.8, 2.7, 1.9, 1.2])
    for i, (xx, hh) in enumerate(zip(bx, bh)):
        col = TAUPE_LIGHT if i < 5 else CARAMEL_CHIP
        ec = TAUPE if i < 5 else CARAMEL
        ax.add_patch(FancyBboxPatch((xx, 46.2), 2.4, hh * 0.72, boxstyle="round,pad=0,rounding_size=0.3",
                                    fc=col, ec=ec, lw=0.75))
    ax.plot([25.6, 25.6], [45.8, 53.6], color=TERRA, lw=1.5, ls="--")
    ax.text(25.6, 54.0, "中位数 709.28", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=TERRA,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.92))
    ax.text(16.0, 44.9, "平稳半区", ha="center", va="center", fontsize=5.8, color=SUB)
    ax.text(36.0, 44.9, "剧烈半区", ha="center", va="center", fontsize=5.8, color=CARAMEL, fontweight="bold")

    _arrow(ax, 49.4, 51.6, 52.8, 51.6, CARAMEL, 1.25)

    # Right: 2 scenario buckets
    buckets = [
        (53.4, 52.2, "小变化组（平稳天气）", "差值 ≤ 709.28", "8 窗 · 768 点（白天 460）", TAUPE_LIGHT, TAUPE, icon_sun),
        (53.4, 44.0, "大变化组（剧烈天气）", "差值 > 709.28", "24 窗 · 2,304 点（白天 1,379）", CARAMEL_CHIP, CARAMEL, icon_cloud),
    ]
    for bx0, by0, bt, bc, bn, bfc, bec, ifn in buckets:
        shadow_rbox(ax, bx0, by0, 42.0, 7.0, fc="white", ec=bec, lw=1.0, r=1.3, shadow_dx=0.2, shadow_dy=-0.22)
        ifn(ax, bx0 + 3.6, by0 + 3.5, s=1.28, color=bec)
        ax.text(bx0 + 7.2, by0 + 4.8, bt, ha="left", va="center", fontsize=7.0, fontweight="bold", color=INK)
        ax.text(bx0 + 7.2, by0 + 2.1, bn, ha="left", va="center", fontsize=5.95, color=SUB)
        ax.add_patch(FancyBboxPatch((bx0 + 29.0, by0 + 2.1), 11.4, 2.8, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=bfc, ec="none"))
        ax.text(bx0 + 34.7, by0 + 3.5, bc, ha="center", va="center", fontsize=5.65, fontweight="bold", color=INK)

    _arrow(ax, 50.0, 41.2, 50.0, 37.2, SAGE, 1.35)

    # Module ③ & ④ side by side (y=3.2..35.2)
    shadow_rbox(ax, 2.4, 3.2, 46.2, 32.0, fc=SAGE_BG, ec=SAGE, lw=1.3, r=2.0)
    pill_badge(ax, 4.4, 32.9, 30.8, 4.2, "③ 同点位双指标公平对比", ec=SAGE, fc="white", fs=7.7)
    shadow_rbox(ax, 4.8, 5.8, 41.4, 24.4, fc="white", ec="#B4CABB", lw=1.0, r=1.4, shadow_dx=0.2, shadow_dy=-0.25)
    rows3 = [
        (24.6, "MAE", "平均绝对误差 · 衡量常规偏差", SAGE_CHIP, SAGE),
        (17.8, "RMSE", "均方根误差 · 重罚极端大错", CARAMEL_CHIP, CARAMEL),
        (11.0, "白天复核", "去除夜间零值 · 检验有效时段", PLUM_CHIP, PLUM),
    ]
    for ry, tag, desc, rfc, rec in rows3:
        ax.add_patch(FancyBboxPatch((7.0, ry - 2.3), 10.6, 4.6, boxstyle="round,pad=0,rounding_size=0.9", fc=rfc, ec=rec, lw=0.8))
        ax.text(12.3, ry, tag, ha="center", va="center", fontsize=6.6, fontweight="bold", color=rec)
        ax.text(19.6, ry, desc, ha="left", va="center", fontsize=6.35, color=INK)
    ax.text(25.5, 7.2, "统一 6:2:2 切分 · 统一 32 测试窗 · 辅助检查 3 个反向窗",
            ha="center", va="center", fontsize=5.8, color=SUB, fontweight="bold")

    _arrow(ax, 49.0, 19.2, 51.4, 19.2, TERRA, 1.35)

    shadow_rbox(ax, 51.8, 3.2, 45.8, 32.0, fc=TERRA_BG, ec=TERRA, lw=1.3, r=2.0)
    pill_badge(ax, 53.8, 32.9, 31.2, 4.2, "④ 最大误差日回溯与适用边界", ec=TERRA, fc="white", fs=7.7)
    shadow_rbox(ax, 54.2, 16.0, 41.0, 14.2, fc="white", ec=TERRA, lw=1.0, r=1.4, shadow_dx=0.2, shadow_dy=-0.25)
    icon_magnifier(ax, 58.2, 25.0, s=1.3, color=TERRA)
    ax.text(76.4, 25.2, "2019-06-07 典型突变日", ha="center", va="center", fontsize=7.25, fontweight="bold", color=TERRA)
    ax.text(74.7, 20.6, "辐照骤增逾万 → 功率跳至 1.421\n纯历史岭回归仅预测 0.695（低估逾半）",
            ha="center", va="center", fontsize=6.15, color=INK, linespacing=1.45)

    shadow_rbox(ax, 54.2, 5.8, 41.0, 8.6, fc=TOP_BG, ec=BORDER_WARM, lw=0.95, r=1.4, shadow_dx=0.18, shadow_dy=-0.22)
    icon_check(ax, 57.8, 10.1, s=1.05, color=SAGE, fill=SAGE_CHIP)
    ax.text(76.4, 11.4, "引出第三题核心动机", ha="center", va="center", fontsize=6.7, fontweight="bold", color=INK)
    ax.text(76.4, 8.2, "引入次日天气预报，检验历史隐状态增益", ha="center", va="center", fontsize=6.0, color=SUB)

    _save(fig, "fig_u_q2_pipeline.png")


# 3. P08 top-right: fig_p5_q2_maxerr.png (7.30 x 3.22 in)
def make_p8_maxerr() -> None:
    df = pd.read_csv(PV / "q2" / "worst_window.csv")
    df["ds"] = pd.to_datetime(df["ds"])
    t_idx = np.arange(len(df))
    ticks = np.linspace(0, len(df) - 1, 7).astype(int)
    labels = [df["ds"].iloc[i].strftime("%m-%d\n%H:%M") for i in ticks]

    fig = plt.figure(figsize=(7.30, 3.22), facecolor=CREAM)
    ax1 = fig.add_axes([0.095, 0.515, 0.875, 0.39])
    _style_axes(ax1, grid_axis="both")
    ax1.fill_between(t_idx, df["AutoRidge"], df["y"], where=(df["y"] > df["AutoRidge"]),
                     color=TERRA, alpha=0.16, label="骤增低估区")
    ax1.plot(t_idx, df["SeasonalNaive"], color=SAGE, lw=1.45, ls="--", label="SeasonalNaive")
    ax1.plot(t_idx, df["AutoRidge"], color=TERRA, lw=1.85, label="AutoRidge")
    ax1.plot(t_idx, df["y"], color=ESPRESSO, lw=2.1, label="实测功率")
    ax1.set_xticks(ticks, [])
    ax1.set_ylabel("功率（原单位）", fontsize=8.3, color=INK, fontweight="bold")
    ax1.set_xlim(0, len(df) - 1)
    ax1.set_ylim(-0.15, float(df["y"].max()) * 1.38)
    ax1.tick_params(axis="y", labelsize=7.5)
    ax1.legend(loc="upper left", ncol=4, fontsize=7.2, frameon=True, facecolor="white", edgecolor=BORDER_WARM, columnspacing=0.9)
    ax1.set_title("a  功率严重低估（实测均值 1.421 vs AutoRidge 0.695）", fontsize=9.1, color=INK, fontweight="bold", loc="left", pad=4)

    ax2 = fig.add_axes([0.095, 0.145, 0.875, 0.285])
    _style_axes(ax2, grid_axis="both")
    ax2.plot(t_idx, df["lmd_totalirrad"], color=PLUM, lw=1.9, label="实测总辐照")
    ax2.plot(t_idx, df["nwp_globalirrad"], color=CARAMEL, lw=1.7, ls="--", label="预报总辐照（未输入）")
    ax2.set_xticks(ticks, labels, fontsize=7.5, color=SUB)
    ax2.set_ylabel("辐照 (W/m²)", fontsize=8.2, color=INK, fontweight="bold")
    ax2.set_xlim(0, len(df) - 1)
    ax2.set_ylim(-20, max(float(df["lmd_totalirrad"].max()), float(df["nwp_globalirrad"].max())) * 1.38)
    ax2.tick_params(axis="y", labelsize=7.5)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.3, frameon=True, facecolor="white", edgecolor=BORDER_WARM)
    ax2.set_title("b  当日辐照骤增（预报已捕获跃升，纯历史无法看见）", fontsize=9.0, color=INK, fontweight="bold", loc="left", pad=4)
    _save(fig, "fig_p5_q2_maxerr.png")


# 4. P08 bottom-right: fig_p5_q2_strat.png (7.30 x 1.72 in) — 1x2 side-by-side warm bars
def make_p8_strat() -> None:
    df = pd.read_csv(PV / "q2" / "change.csv")
    df = df[df["mask"] == "all"].set_index(["change", "model"])

    fig = plt.figure(figsize=(7.30, 1.72), facecolor=CREAM)
    xs = np.arange(2); bw = 0.32

    ax1 = fig.add_axes([0.085, 0.21, 0.39, 0.61])
    _style_axes(ax1, grid_axis="y")
    sn_mae = [df.loc[("small", "SeasonalNaive"), "mae"], df.loc[("large", "SeasonalNaive"), "mae"]]
    ar_mae = [df.loc[("small", "AutoRidge"), "mae"], df.loc[("large", "AutoRidge"), "mae"]]
    ax1.bar(xs - bw / 2, sn_mae, bw, color=TAUPE, label="SeasonalNaive")
    ax1.bar(xs + bw / 2, ar_mae, bw, color=CARAMEL, label="AutoRidge")
    for i, (a, b) in enumerate(zip(sn_mae, ar_mae)):
        ax1.text(i - bw / 2, a + 0.015, f"{a:.3f}", ha="center", va="bottom", fontsize=7.3, color=SUB, fontweight="bold")
        ax1.text(i + bw / 2, b + 0.015, f"{b:.3f}", ha="center", va="bottom", fontsize=7.3, color=CARAMEL, fontweight="bold")
    ax1.set_xticks(xs, ["小变化组 (8 窗)", "大变化组 (24 窗)"], fontsize=7.9, color=INK)
    ax1.set_ylabel("MAE", fontsize=8.0, color=INK, fontweight="bold")
    ax1.set_ylim(0, 0.72)
    ax1.tick_params(axis="y", labelsize=7.2)
    ax1.legend(loc="upper left", ncol=2, fontsize=6.7, frameon=True, facecolor="white", edgecolor=BORDER_WARM, columnspacing=0.7)
    ax1.set_title("MAE（小变化组反转：昨日重放略优）", fontsize=8.5, color=INK, fontweight="bold", loc="left", pad=4)

    ax2 = fig.add_axes([0.57, 0.21, 0.39, 0.61])
    _style_axes(ax2, grid_axis="y")
    sn_rmse = [df.loc[("small", "SeasonalNaive"), "rmse"], df.loc[("large", "SeasonalNaive"), "rmse"]]
    ar_rmse = [df.loc[("small", "AutoRidge"), "rmse"], df.loc[("large", "AutoRidge"), "rmse"]]
    ax2.bar(xs - bw / 2, sn_rmse, bw, color=TAUPE, label="SeasonalNaive")
    ax2.bar(xs + bw / 2, ar_rmse, bw, color=SAGE, label="AutoRidge")
    for i, (a, b) in enumerate(zip(sn_rmse, ar_rmse)):
        ax2.text(i - bw / 2, a + 0.025, f"{a:.3f}", ha="center", va="bottom", fontsize=7.3, color=SUB, fontweight="bold")
        ax2.text(i + bw / 2, b + 0.025, f"{b:.3f}", ha="center", va="bottom", fontsize=7.3, color=SAGE, fontweight="bold")
    ax2.set_xticks(xs, ["小变化组 (8 窗)", "大变化组 (24 窗)"], fontsize=7.9, color=INK)
    ax2.set_ylabel("RMSE", fontsize=8.0, color=INK, fontweight="bold")
    ax2.set_ylim(0, 1.38)
    ax2.tick_params(axis="y", labelsize=7.2)
    ax2.legend(loc="upper left", ncol=2, fontsize=6.7, frameon=True, facecolor="white", edgecolor=BORDER_WARM, columnspacing=0.7)
    ax2.set_title("RMSE（两组均岭回归胜出，抗大错）", fontsize=8.5, color=INK, fontweight="bold", loc="left", pad=4)
    _save(fig, "fig_p5_q2_strat.png")


# 5. P10: fig_u_q3_eda.png (7.74 x 4.30 in)
def make_q3_eda() -> None:
    eda = json.loads((Q3 / "eda_summary.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(7.74, 4.30), facecolor=CREAM)

    ax1 = fig.add_axes([0.085, 0.56, 0.38, 0.34])
    _style_axes(ax1, grid_axis="y")
    sites = ["电站 A\n(8 MW)", "电站 B\n(15 MW)", "电站 C\n(25 MW)"]
    xs = np.arange(3)
    v3p = [eda["q1_photovoltaic_physics"][s]["models"]["3p"]["nMAE_pct"] for s in ("A", "B", "C")]
    vhgb = [eda["q1_photovoltaic_physics"][s]["nonparametric_hgb_5fold_nMAE_pct"] for s in ("A", "B", "C")]
    w = 0.34
    ax1.bar(xs - w / 2, v3p, w, color=SAGE, label="三参数物理模型")
    ax1.bar(xs + w / 2, vhgb, w, color=TAUPE, label="梯度提升树 (5 折)")
    for i, (a, b) in enumerate(zip(v3p, vhgb)):
        ax1.text(i - w / 2, a + 0.012, f"{a:.3f}", ha="center", va="bottom", fontsize=7.6, color=SAGE, fontweight="bold")
        ax1.text(i + w / 2, b + 0.012, f"{b:.3f}", ha="center", va="bottom", fontsize=7.3, color=SUB)
    ax1.set_xticks(xs, sites, fontsize=8.3, color=INK)
    ax1.set_ylabel("归一化误差 (%)", fontsize=8.6, color=INK, fontweight="bold")
    ax1.set_ylim(0, 0.56)
    ax1.legend(loc="upper right", fontsize=7.3, ncol=2, columnspacing=0.6, handlelength=1.0, frameon=True, facecolor="white", edgecolor=BORDER_WARM)
    ax1.set_title("a  物理转换模型优于非参数树模型", fontsize=9.8, color=INK, fontweight="bold", loc="left", pad=6)

    ax2 = fig.add_axes([0.555, 0.56, 0.415, 0.34])
    _style_axes(ax2, grid_axis="y")
    ac = eda["q5_cross_day_memory"]["daily_autocorr_lag1_7"]
    e_key = [k for k in ac.keys() if "e_k" in k][0]
    lags = np.array([1, 2, 3, 4])
    vk = [ac["k_day_lmd"]["pooled"][f"lag{l}"] for l in lags]
    ve = [ac[e_key]["pooled"][f"lag{l}"] for l in lags]
    ax2.bar(lags - 0.18, vk, 0.34, color=CARAMEL, label="日均归一化光照")
    ax2.bar(lags + 0.18, ve, 0.34, color=TERRA, label="天气预报误差")
    ax2.axhline(0, color=SPINE, lw=0.9)
    for l, a, b in zip(lags, vk, ve):
        ax2.text(l - 0.18, a + 0.02, f"{a:.2f}", ha="center", va="bottom", fontsize=7.4, color=CARAMEL, fontweight="bold")
        ax2.text(l + 0.18, b + (0.02 if b >= 0 else -0.02), f"{b:.2f}", ha="center",
                 va="bottom" if b >= 0 else "top", fontsize=7.4, color=TERRA)
    ax2.set_xticks(lags, [f"滞后 {l} 天" for l in lags], fontsize=8.2, color=INK)
    ax2.set_ylabel("自相关系数", fontsize=8.6, color=INK, fontweight="bold")
    ax2.set_ylim(-0.12, 0.78)
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", edgecolor=BORDER_WARM)
    ax2.set_title("b  天气状态强持续，预报误差几乎无记忆", fontsize=9.8, color=INK, fontweight="bold", loc="left", pad=6)

    ax3 = fig.add_axes([0.085, 0.105, 0.885, 0.285])
    _style_axes(ax3, grid_axis="y")
    wi = eda["q3_within_day_and_wiener"]
    ow = wi["wiener_exact_unit_oracle"]
    pw = wi["pooled_wiener_summary"]
    names = ["电站 A", "电站 B", "电站 C", "三站均值"]
    sm_vals = [ow[s]["Oracle_Smooth_nMAE_pct"] for s in ("A", "B", "C")] + [pw["Oracle_Smooth_nMAE_pct"]]
    sc_vals = [ow[s]["Oracle_Scale_nMAE_pct"] for s in ("A", "B", "C")] + [pw["Oracle_Scale_nMAE_pct"]]
    wn_vals = [ow[s]["global_opt_nMAE_pct"] for s in ("A", "B", "C")] + [pw["global_opt_nMAE_pct"]]
    xx = np.arange(4); bw = 0.24
    ax3.bar(xx - bw, sm_vals, bw, color=TAUPE, label="纯平滑曲线")
    ax3.bar(xx, sc_vals, bw, color=CARAMEL, label="纯比例缩放曲线")
    ax3.bar(xx + bw, wn_vals, bw, color=SAGE, label="最优加权混合（去噪 + 留细节）")
    for i, (sm, sc, wn) in enumerate(zip(sm_vals, sc_vals, wn_vals)):
        ax3.text(i - bw, sm + 0.025, f"{sm:.3f}", ha="center", va="bottom", fontsize=7.3, color=SUB)
        ax3.text(i, sc + 0.025, f"{sc:.3f}", ha="center", va="bottom", fontsize=7.3, color=CARAMEL)
        ax3.text(i + bw, wn + 0.025, f"{wn:.3f}", ha="center", va="bottom", fontsize=7.6, color=SAGE, fontweight="bold")
    ax3.set_xticks(xx, names, fontsize=8.8, color=INK)
    ax3.set_ylabel("理想日均下误差 (%)", fontsize=8.5, color=INK, fontweight="bold")
    ax3.set_ylim(1.30, 2.24)
    ax3.legend(loc="upper right", ncol=3, fontsize=7.5, columnspacing=1.0, frameon=True, facecolor="white", edgecolor=BORDER_WARM)
    ax3.set_title("c  日内曲线加权平滑可进一步降低波动误差（三站均值再降 0.043 个百分点）",
                  fontsize=9.6, color=INK, fontweight="bold", loc="left", pad=6)
    _save(fig, "fig_u_q3_eda.png")


# 6. P12: fig_u_q3_ablation_forest.png (7.74 x 2.34 in)
def make_q3_forest() -> None:
    summary = json.loads((Q3 / "summary_agy.json").read_text(encoding="utf-8"))
    raw = {r["pair"]: r for r in summary["pairwise_attributions"]}

    selected = [
        ("A2 - A1", "本文模型 vs 无平滑 HMM"),
        ("A2 - Diag_Alpha05", "学习权重 α vs 固定 α=0.5"),
        ("A3 - A2", "分档平滑 vs 单参数平滑"),
        ("A3 - Diag_StateWiener", "按预报分档 vs 按隐状态分档"),
        ("A5 - Diag_T_pool", "HMM+树融合 vs 纯树模型"),
    ]

    fig = plt.figure(figsize=(7.74, 2.34), facecolor=CREAM)
    ax = fig.add_axes([0.30, 0.23, 0.67, 0.65])
    _style_axes(ax, grid_axis="x")
    ax.axvline(0.0, color=SPINE, ls="--", lw=1.2, zorder=1)
    for i, (key, label) in enumerate(selected):
        r = raw[key]
        d, lo, hi, span0 = r["table_a_diff_pp"], r["pct_ci95_lo_pp"], r["pct_ci95_hi_pp"], r["spans_zero_pct"]
        col = TAUPE if span0 else (SAGE if r["lhs"] == "A2" else CARAMEL)
        ax.plot([lo, hi], [i, i], color=col, lw=2.8, solid_capstyle="round", zorder=2)
        ax.scatter([d], [i], color=col, s=50, zorder=3, edgecolors="white", lw=0.9)
        tag = f"{d:+.4f}" + (" (跨 0，无定论)" if span0 else f" ({r['fold_wins_of_7']}/7 折胜)")
        if span0 or key == "A5 - Diag_T_pool":
            ax.text(hi + 0.004, i, tag, va="center", ha="left", fontsize=7.8,
                    color=SUB if span0 else col, fontweight="normal" if span0 else "bold")
        else:
            ax.text(lo - 0.004, i, tag, va="center", ha="right", fontsize=7.8, color=col, fontweight="bold")

    ax.set_yticks(range(len(selected)), [x[1] for x in selected], fontsize=8.4, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(-0.165, 0.072)
    ax.set_xlabel("主验证误差差值（百分点；负值表示左侧模型更好）", fontsize=8.4, color=INK, fontweight="bold")
    ax.set_title("关键消融对比：95% 置信区间（按 7 天时间块自助抽样 2,000 次）",
                 fontsize=9.4, color=INK, fontweight="bold", loc="left", pad=5)
    _save(fig, "fig_u_q3_ablation_forest.png")


# 7. P13: fig_u_q3_counter_ceiling.png (7.00 x 5.56 in) — Full-height 2-row warm hero
def make_q3_counter_ceiling() -> None:
    eda_v2 = json.loads((Q3 / "eda_v2_residual_summary.json").read_text(encoding="utf-8"))
    kd = eda_v2["2_daily_kday_models"]["A"]
    ou = eda_v2["3_three_block_ou_kf"]["A"]
    oc = eda_v2["1_oracle_ceiling_decomposition"]["A"]

    fig = plt.figure(figsize=(7.00, 5.56), facecolor=CREAM)
    bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=CREAM)
    bg.set_xlim(0, 100); bg.set_ylim(0, 100); bg.axis("off")

    # Top panel: alternative models error penalty
    ax1 = fig.add_axes([0.21, 0.56, 0.74, 0.36])
    _style_axes(ax1, grid_axis="x")
    models = [
        ("4 态 HMM", kd["HMM_D4_K4"]["delta_vs_A2_pp"], CARAMEL),
        ("5 态 HMM", kd["HMM_D4_K5"]["delta_vs_A2_pp"], CARAMEL),
        ("平滑样条", kd["L1_Calib_nodoy"]["delta_vs_A2_pp"], TERRA),
        ("线性卡尔曼", kd["KF_OU_lin"]["delta_vs_A2_pp"], TERRA),
        ("对数卡尔曼", kd["KF_OU_logit"]["delta_vs_A2_pp"], TERRA),
        ("分时段卡尔曼", ou["OU3_blk_minus_A2_pp"], TERRA),
        ("仅用原始预报", kd["k_day_nwp"]["delta_vs_A2_pp"], TAUPE),
    ]
    ys = np.arange(len(models))
    vals = [m[1] for m in models]
    ax1.barh(ys, vals, height=0.60, color=[m[2] for m in models])
    for y, v in zip(ys, vals):
        ax1.text(v + 0.006, y, f"+{v:.3f} pp", va="center", ha="left", fontsize=8.0, color=INK, fontweight="bold")
    ax1.set_yticks(ys, [m[0] for m in models], fontsize=8.6, color=INK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 0.405)
    ax1.set_xlabel("相对三态 HMM 多出的主验证误差（百分点）", fontsize=8.6, color=INK, fontweight="bold")
    ax1.set_title("a  其他经典随机过程相对三态 HMM 落后幅度（支持假设 H2）", fontsize=10.0, color=INK, fontweight="bold", loc="left", pad=6)

    # Bottom panel: 4-layer theoretical error ceiling
    ax2 = fig.add_axes([0.11, 0.105, 0.84, 0.335])
    _style_axes(ax2, grid_axis="y")
    layers = [
        ("本文\n三态 HMM", oc["A2"], PLUM),
        ("已知\n真实温度", oc["TempOracle"], "#A67C82"),
        ("已知\n日均光照", oc["KdayOracle_aGlob"], CARAMEL),
        ("已知\n3时段光照", oc["Block3Oracle"], OCHRE),
        ("物理下限\n(云团噪声)", oc["PhysFloor"], SAGE),
    ]
    xs = np.arange(len(layers))
    lvals = [x[1] for x in layers]
    ax2.bar(xs, lvals, width=0.52, color=[x[2] for x in layers], zorder=3)
    for x, v in zip(xs, lvals):
        ax2.text(x, v + 0.07, f"{v:.3f}%", ha="center", va="bottom", fontsize=8.5, color=INK, fontweight="bold")
    # Clean drop annotations (zero overlap with value labels)
    ax2.annotate("−1.054 pp\n不可测天气冲击",
                 xy=(2.0, 2.02), xytext=(2.25, 2.98),
                 ha="center", va="center", fontsize=7.5, fontweight="bold", color=CARAMEL,
                 bbox=dict(boxstyle="round,pad=0.26", fc=CARAMEL_BG, ec=CARAMEL, lw=0.75),
                 arrowprops=dict(arrowstyle="-|>", color=CARAMEL, lw=1.05))
    ax2.annotate("−1.094 pp\n高频云团噪声",
                 xy=(4.0, 0.68), xytext=(3.88, 2.22),
                 ha="center", va="center", fontsize=7.5, fontweight="bold", color=SAGE,
                 bbox=dict(boxstyle="round,pad=0.26", fc=SAGE_BG, ec=SAGE, lw=0.75),
                 arrowprops=dict(arrowstyle="-|>", color=SAGE, lw=1.05))
    ax2.set_xticks(xs, [x[0] for x in layers], fontsize=8.4, color=INK)
    ax2.set_ylim(0, 3.60)
    ax2.set_ylabel("归一化误差 (%)", fontsize=8.6, color=INK, fontweight="bold")
    ax2.set_title("b  四层理论误差下界拆解（175 天主验证，剩余大头已属不可测随机扰动）", fontsize=9.8, color=INK, fontweight="bold", loc="left", pad=6)
    _save(fig, "fig_u_q3_counter_ceiling.png")


# 8. P14 top-right: fig_p7_trans_matrix.png (3.05 x 2.28 in) — Warm caramel heatmap
def make_p14_trans() -> None:
    hm = json.loads((Q3 / "hmm_matrix_agy.json").read_text(encoding="utf-8"))
    A = np.array(hm["A_365d"], float)
    mu0 = hm["mu0_orig_365d"]

    fig = plt.figure(figsize=(3.05, 2.28), facecolor=CREAM)
    ax = fig.add_axes([0.27, 0.16, 0.68, 0.69], facecolor=CREAM)
    ax.imshow(A, cmap=WARM_HEAT_CMAP, vmin=0.0, vmax=0.86, aspect="auto")
    ax.set_xticks([0, 1, 2], ["阴天", "多云", "晴朗"], fontsize=7.8, color=INK)
    ax.set_yticks([0, 1, 2], [f"阴天\n({mu0[0]:.2f})", f"多云\n({mu0[1]:.2f})", f"晴朗\n({mu0[2]:.2f})"], fontsize=7.3, color=INK)
    for r in range(3):
        for c in range(3):
            v = A[r, c]
            ax.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=8.6,
                    color="white" if v > 0.48 else INK, fontweight="bold" if r == c else "normal")
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color(BORDER_WARM)
        ax.spines[sp].set_linewidth(0.85)
    ax.tick_params(length=0)
    ax.set_title("全年 365 天转移矩阵 A", fontsize=8.9, color=INK, fontweight="bold", pad=6)
    _save(fig, "fig_p7_trans_matrix.png")


# 9. P14 bottom-right: fig_u_q3_alpha_drift.png (4.20 x 2.22 in) — Warm plum + terracotta drift
def make_p14_alpha_drift() -> None:
    summary = json.loads((Q3 / "summary_agy.json").read_text(encoding="utf-8"))
    s2_res = json.loads((Q3 / "stage2_result_agy.json").read_text(encoding="utf-8"))
    hm = json.loads((Q3 / "hmm_matrix_agy.json").read_text(encoding="utf-8"))

    labels = ["折1", "折2", "折3", "折4", "折5", "折6", "折7", "11月", "全年"]
    vals = [summary["per_fold_params"][f"F{i}"]["alpha_global"] for i in range(1, 8)] + [
        s2_res["single_run_fit_info"]["alpha_global"],
        hm["alpha_global_365d"],
    ]
    xs = np.arange(len(labels))

    fig = plt.figure(figsize=(4.20, 2.22), facecolor=CREAM)
    ax = fig.add_axes([0.145, 0.21, 0.815, 0.65])
    _style_axes(ax, grid_axis="y")
    ax.plot(xs[:7], vals[:7], color=PLUM, marker="o", lw=2.1, markersize=5.0, label="滚动验证折（1–11月）")
    ax.plot(xs[6:], vals[6:], color=TERRA, marker="s", lw=2.0, ls="--", markersize=5.2, label="年末扩展（333d/365d）")
    for xi, v in zip(xs, vals):
        dy = 0.028 if xi not in (5,) else -0.058
        va = "bottom" if dy > 0 else "top"
        ax.text(xi, v + dy, f"{v:.2f}", ha="center", va=va, fontsize=6.8,
                color=TERRA if xi >= 7 else INK, fontweight="bold")
    ax.axhline(0.50, color=TAUPE, ls=":", lw=1.0)
    ax.set_xticks(xs, labels, fontsize=7.3, color=INK)
    ax.set_ylabel("平滑权重 α", fontsize=8.2, color=INK, fontweight="bold")
    ax.set_ylim(0.45, 1.05)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.14), fontsize=6.9, frameon=True, facecolor="white", edgecolor=BORDER_WARM)
    ax.set_title("平滑权重随季节变化：夏降冬升（11月=333天拟合）", fontsize=8.8, color=INK, fontweight="bold", loc="left", pad=5)
    _save(fig, "fig_u_q3_alpha_drift.png")


if __name__ == "__main__":
    make_p5_q1_curve()
    make_q2_pipeline()
    make_p8_maxerr()
    make_p8_strat()
    make_q3_eda()
    make_q3_forest()
    make_q3_counter_ceiling()
    make_p14_trans()
    make_p14_alpha_drift()
    print("OK: generated 9 unified warm cream (zero-blue) 300 DPI charts")
