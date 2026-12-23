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


# 2. P07: fig_u_q2_pipeline.png (7.74 x 5.56 in) — Warm non-blue 5-model × 2×3=6 cross-scenario Agentic Workflow
def make_q2_pipeline() -> None:
    fig = plt.figure(figsize=(7.74, 5.56), facecolor=CREAM)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=CREAM)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    ax.text(2.4, 96.2, "第二题：5 方法 × 2×3 交叉场景 Agentic Workflow",
            ha="left", va="center", fontsize=10.5, fontweight="bold", color=INK)
    legends = [
        (56.0, "纯历史(3)", lambda cx, cy: icon_gear(ax, cx, cy, s=1.08, color=CARAMEL, fill=CARAMEL_CHIP)),
        (71.0, "天气融合(2)", lambda cx, cy: icon_sun(ax, cx, cy, s=1.02, color=SAGE)),
        (86.8, "6 交叉场景", lambda cx, cy: icon_scale(ax, cx, cy, s=1.06, color=PLUM)),
    ]
    for lx, lbl, dfn in legends:
        ax.add_patch(FancyBboxPatch((lx - 2.1, 94.1), 13.6 if len(lbl) > 4 else 11.4, 4.1,
                                    boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=TOP_BG, ec=BORDER_WARM, lw=0.85, zorder=2))
        dfn(lx, 96.15)
        ax.text(lx + 1.8, 96.15, lbl, ha="left", va="center", fontsize=5.8, color=INK, fontweight="bold", zorder=3)

    # Module ①: 5 Models inside SAME train_validation_test() (y=68.8..91.4)
    shadow_rbox(ax, 2.4, 68.8, 95.2, 22.6, fc=PLUM_BG, ec=PLUM, lw=1.3, r=2.0)
    pill_badge(ax, 4.4, 89.1, 41.2, 4.2, "① 同一工作流接入 5 种方法（弃用昨日重放）", ec=PLUM, fc="white", fs=7.5)
    ax.text(95.4, 89.0, "严格同窗 · tune → fit_frozen → forecast", ha="right", va="center", fontsize=5.95, fontweight="bold", color=PLUM)

    # Left group: 3 pure-history context-window models
    shadow_rbox(ax, 4.6, 71.2, 54.4, 15.6, fc="white", ec=CARAMEL, lw=1.0, r=1.4, shadow_dx=0.2, shadow_dy=-0.25)
    ax.text(31.8, 84.8, "基础纯历史模型（3 个，仅读过去 D 天功率）", ha="center", va="center", fontsize=6.5, fontweight="bold", color=CARAMEL)
    pure_specs = [
        (6.2, 16.0, "RidgeHist", "L2 线性回归", "CV 调 α", CARAMEL_CHIP, CARAMEL),
        (23.8, 16.0, "Theta", "季节分解状态", "严格 D 天", TAUPE_LIGHT, SUB),
        (41.4, 16.0, "LGBMHist", "L1 梯度提升树", "CV 调树参", TERRA_BG, TERRA),
    ]
    for mx, mw, mt, ms, mtag, mfc, mec in pure_specs:
        ax.add_patch(FancyBboxPatch((mx, 73.0), mw, 9.6, boxstyle="round,pad=0,rounding_size=1.0",
                                    fc="#FCFBF9", ec=mec, lw=0.9))
        ax.text(mx + mw / 2, 79.8, mt, ha="center", va="center", fontsize=6.85, fontweight="bold", color=INK)
        ax.text(mx + mw / 2, 76.8, ms, ha="center", va="center", fontsize=5.55, color=SUB)
        ax.add_patch(FancyBboxPatch((mx + 2.0, 73.8), mw - 4.0, 2.0, boxstyle="round,pad=0,rounding_size=0.6", fc=mfc, ec="none"))
        ax.text(mx + mw / 2, 74.8, mtag, ha="center", va="center", fontsize=5.0, fontweight="bold", color=mec)

    # Right group: 2 NWP weather-aware models
    shadow_rbox(ax, 60.8, 71.2, 34.6, 15.6, fc=SAGE_BG, ec=SAGE, lw=1.1, r=1.4, shadow_dx=0.2, shadow_dy=-0.25)
    ax.text(78.1, 84.8, "新增天气融合模型（2 个，NWP 校准）", ha="center", va="center", fontsize=6.45, fontweight="bold", color=SAGE)
    nwp_specs = [
        (62.4, 15.0, "RidgeNWP", "D 天+7 列 NWP", "CV 调 α", SAGE_CHIP, SAGE),
        (78.8, 15.0, "LGBMNWP", "D 天+7 列 NWP", "CV 调树参", SAGE_CHIP, SAGE),
    ]
    for mx, mw, mt, ms, mtag, mfc, mec in nwp_specs:
        ax.add_patch(FancyBboxPatch((mx, 73.0), mw, 9.6, boxstyle="round,pad=0,rounding_size=1.0",
                                    fc="white", ec=mec, lw=0.95))
        ax.text(mx + mw / 2, 79.8, mt, ha="center", va="center", fontsize=6.85, fontweight="bold", color=SAGE)
        ax.text(mx + mw / 2, 76.8, ms, ha="center", va="center", fontsize=5.35, color=SUB)
        ax.add_patch(FancyBboxPatch((mx + 1.8, 73.8), mw - 3.6, 2.0, boxstyle="round,pad=0,rounding_size=0.6", fc=mfc, ec="none"))
        ax.text(mx + mw / 2, 74.8, mtag, ha="center", va="center", fontsize=5.0, fontweight="bold", color=mec)

    _arrow(ax, 50.0, 68.4, 50.0, 64.6, CARAMEL, 1.35)

    # Module ②: 2×3 = 6 Cross-Scenario Matrix (y=36.6..62.6)
    shadow_rbox(ax, 2.4, 36.6, 95.2, 26.0, fc=CARAMEL_BG, ec=CARAMEL, lw=1.3, r=2.0)
    pill_badge(ax, 4.4, 60.3, 40.5, 4.2, "② 2 × 3 = 6 交叉场景设计（全部预测次日 1 天）", ec=CARAMEL, fc="white", fs=7.45)
    icon_lock(ax, 72.2, 60.3, s=0.98, color=PLUM, fill=PLUM_CHIP)
    ax.text(74.2, 60.3, "统一 h=96 · 60/20/20 切分", ha="left", va="center", fontsize=6.15, fontweight="bold", color=PLUM)

    # Mini 2×3 matrix card inside Module ②
    shadow_rbox(ax, 4.8, 39.2, 90.4, 18.6, fc="white", ec=CARAMEL, lw=1.0, r=1.4, shadow_dx=0.2, shadow_dy=-0.25)
    col_x = [26.8, 50.0, 73.2]
    col_titles = ["小窗 · 3 天（288 步）", "中窗 · 6 天（576 步）", "大窗 · 14 天（1,344 步）"]
    col_subs = ["短期惯性 · 周期少", "均衡记忆 · 兼顾变化", "跨两周统计 · 样本多"]
    for cx, ct, cs in zip(col_x, col_titles, col_subs):
        ax.text(cx, 55.3, ct, ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)
        ax.text(cx, 53.0, cs, ha="center", va="center", fontsize=5.3, color=SUB)

    row_y = [46.6, 40.8]
    row_labels = [("平稳天气", "8 窗 · ≤709.28", TAUPE_LIGHT, TAUPE), ("剧烈天气", "24 窗 · >709.28", CARAMEL_CHIP, CARAMEL)]
    for ri, (ry, (rlbl, rsub, rfc, rec)) in enumerate(zip(row_y, row_labels)):
        ax.add_patch(FancyBboxPatch((6.8, ry), 11.4, 4.6, boxstyle="round,pad=0,rounding_size=0.9", fc=rfc, ec=rec, lw=0.85))
        ax.text(12.5, ry + 2.95, rlbl, ha="center", va="center", fontsize=6.25, fontweight="bold", color=INK)
        ax.text(12.5, ry + 1.15, rsub, ha="center", va="center", fontsize=4.85, color=SUB)
        cells = [
            ["S1 · 平·3d", "S2 · 平·6d", "S3 · 平·14d"],
            ["S4 · 剧·3d", "S5 · 剧·6d", "S6 · 剧·14d"],
        ]
        c_desc = [
            ["768 点 · 5 方法", "768 点 · 5 方法", "768 点 · 5 方法"],
            ["2,304 点 · 5 方法", "2,304 点 · 5 方法", "2,304 点 · 5 方法"],
        ]
        for ci, cx in enumerate(col_x):
            b_fc = SAGE_BG if (ri == 1 and ci >= 1) else (TOP_BG if ri == 0 else "#FCF6EF")
            b_ec = SAGE if (ri == 1 and ci >= 1) else (TAUPE if ri == 0 else CARAMEL)
            ax.add_patch(FancyBboxPatch((cx - 10.2, ry), 20.4, 4.6, boxstyle="round,pad=0,rounding_size=0.85", fc=b_fc, ec=b_ec, lw=0.9))
            ax.text(cx, ry + 2.95, cells[ri][ci], ha="center", va="center", fontsize=6.25, fontweight="bold", color=INK)
            ax.text(cx, ry + 1.2, c_desc[ri][ci], ha="center", va="center", fontsize=4.95, color=SUB)

    _arrow(ax, 50.0, 36.2, 50.0, 32.8, SAGE, 1.35)

    # Module ③ & ④ side by side (y=3.2..30.8)
    shadow_rbox(ax, 2.4, 3.2, 46.2, 27.6, fc=SAGE_BG, ec=SAGE, lw=1.3, r=2.0)
    pill_badge(ax, 4.4, 28.5, 31.4, 4.2, "③ 统一口径与 30 格误差矩阵", ec=SAGE, fc="white", fs=7.5)
    shadow_rbox(ax, 4.8, 5.6, 41.4, 20.4, fc="white", ec="#B4CABB", lw=1.0, r=1.4, shadow_dx=0.2, shadow_dy=-0.25)
    rows3 = [
        (21.2, "5 × 6 = 30", "交叉场景下全量输出 MAE 与 RMSE", SAGE_CHIP, SAGE),
        (15.2, "同输入窗口", "3d/6d/14d 均严格截断至对应天数", CARAMEL_CHIP, CARAMEL),
        (9.2, "物理边界", "ML/NWP 非负裁剪；Theta 记负值数", PLUM_CHIP, PLUM),
    ]
    for ry, tag, desc, rfc, rec in rows3:
        ax.add_patch(FancyBboxPatch((6.8, ry - 2.0), 11.8, 4.0, boxstyle="round,pad=0,rounding_size=0.8", fc=rfc, ec=rec, lw=0.8))
        ax.text(12.7, ry, tag, ha="center", va="center", fontsize=5.8, fontweight="bold", color=rec)
        ax.text(19.9, ry, desc, ha="left", va="center", fontsize=5.85, color=INK)

    _arrow(ax, 49.0, 17.0, 51.4, 17.0, TERRA, 1.35)

    shadow_rbox(ax, 51.8, 3.2, 45.8, 27.6, fc=TERRA_BG, ec=TERRA, lw=1.3, r=2.0)
    pill_badge(ax, 53.8, 28.5, 31.8, 4.2, "④ 双典型大误差窗口回溯", ec=TERRA, fc="white", fs=7.5)
    shadow_rbox(ax, 54.2, 15.6, 41.0, 10.4, fc="white", ec=TERRA, lw=0.95, r=1.4, shadow_dx=0.2, shadow_dy=-0.25)
    icon_magnifier(ax, 58.0, 20.8, s=1.15, color=TERRA)
    ax.text(76.2, 22.8, "6 月 7 日：骤晴日（预报准确）", ha="center", va="center", fontsize=6.55, fontweight="bold", color=TERRA)
    ax.text(76.2, 18.6, "纯历史 0.41–1.42 → RidgeNWP 0.17–0.30", ha="center", va="center", fontsize=5.7, color=INK)

    shadow_rbox(ax, 54.2, 5.6, 41.0, 8.6, fc=TOP_BG, ec=BORDER_WARM, lw=0.95, r=1.4, shadow_dx=0.18, shadow_dy=-0.22)
    icon_check(ax, 57.8, 9.9, s=1.0, color=SAGE, fill=SAGE_CHIP)
    ax.text(76.2, 11.4, "6 月 6 日：NWP 预报失准日", ha="center", va="center", fontsize=6.45, fontweight="bold", color=INK)
    ax.text(76.2, 8.0, "预报低估 2,117 → 纯历史 0.39 胜 NWP 0.61", ha="center", va="center", fontsize=5.65, color=SUB)

    _save(fig, "fig_u_q2_pipeline.png")


# 3. P08 top-right: fig_p5_q2_maxerr.png (7.30 x 3.22 in) — 6月7日骤晴窗 (6d context, 5 models)
def make_p8_maxerr() -> None:
    fc = pd.read_csv(ROOT / "q1_q2_pvod" / "outputs" / "q2_v3" / "ctx_6d" / "test_comparison_forecasts.csv",
                     parse_dates=["origin", "ds"])
    sub = fc[fc["origin"].astype(str).str.startswith("2019-06-07")]
    df = sub.pivot(index=["origin", "ds", "lead", "y"], columns="model", values="y_pred").reset_index().sort_values("ds")
    # Merge actual irradiance from station00 worst_window_5m.csv (same origin!)
    irr = pd.read_csv(PV / "q2_v2" / "worst_window_5m.csv", parse_dates=["ds"])[["ds", "nwp_globalirrad", "lmd_totalirrad"]]
    df = df.merge(irr, on="ds", how="left")
    t_idx = np.arange(len(df))
    ticks = np.linspace(0, len(df) - 1, 7).astype(int)
    labels = [df["ds"].iloc[i].strftime("%m-%d\n%H:%M") for i in ticks]
    m_rh = float(np.mean(np.abs(df["RidgeHist"] - df["y"])))
    m_th = float(np.mean(np.abs(df["Theta"] - df["y"])))
    m_rn = float(np.mean(np.abs(df["RidgeNWP"] - df["y"])))
    m_ln = float(np.mean(np.abs(df["LGBMNWP"] - df["y"])))

    fig = plt.figure(figsize=(7.30, 3.22), facecolor=CREAM)
    ax1 = fig.add_axes([0.095, 0.515, 0.875, 0.39])
    _style_axes(ax1, grid_axis="both")
    ax1.fill_between(t_idx, df["RidgeHist"], df["y"], where=(df["y"] > df["RidgeHist"]),
                     color=CARAMEL_CHIP, alpha=0.55, zorder=1)
    ax1.plot(t_idx, df["Theta"], color=TAUPE, lw=1.35, ls=":", label=f"Theta ({m_th:.3f})", zorder=2)
    ax1.plot(t_idx, df["RidgeHist"], color=CARAMEL, lw=1.75, ls="--", label=f"RidgeHist ({m_rh:.3f})", zorder=3)
    ax1.plot(t_idx, df["LGBMNWP"], color=PLUM, lw=1.55, label=f"LGBMNWP ({m_ln:.3f})", zorder=4)
    ax1.plot(t_idx, df["RidgeNWP"], color=SAGE, lw=2.05, label=f"RidgeNWP ({m_rn:.3f})", zorder=5)
    ax1.plot(t_idx, df["y"], color=ESPRESSO, lw=2.15, label="实测功率", zorder=6)
    ax1.set_xticks(ticks, [])
    ax1.set_ylabel("功率（原单位）", fontsize=8.2, color=INK, fontweight="bold")
    ax1.set_xlim(0, len(df) - 1)
    ax1.set_ylim(-0.18, float(df["y"].max()) * 1.44)
    ax1.tick_params(axis="y", labelsize=7.4)
    ax1.legend(loc="upper left", ncol=3, fontsize=6.55, frameon=True, facecolor="white",
               edgecolor=BORDER_WARM, columnspacing=0.8, handlelength=1.4)
    ax1.set_title("a  6 月 7 日骤晴窗（中窗 6d）：纯历史低估逾半，RidgeNWP 降 62.4%", fontsize=8.8, color=INK, fontweight="bold", loc="left", pad=4)

    ax2 = fig.add_axes([0.095, 0.145, 0.875, 0.285])
    _style_axes(ax2, grid_axis="both")
    ax2.plot(t_idx, df["lmd_totalirrad"], color=PLUM, lw=1.9, label="实测总辐照 (30,463)")
    ax2.plot(t_idx, df["nwp_globalirrad"], color=CARAMEL, lw=1.7, ls="--", label="预报总辐照 (29,898，已捕获跃升)")
    ax2.set_xticks(ticks, labels, fontsize=7.4, color=SUB)
    ax2.set_ylabel("辐照 (W/m²)", fontsize=8.1, color=INK, fontweight="bold")
    ax2.set_xlim(0, len(df) - 1)
    ax2.set_ylim(-20, max(float(df["lmd_totalirrad"].max()), float(df["nwp_globalirrad"].max())) * 1.38)
    ax2.tick_params(axis="y", labelsize=7.4)
    ax2.legend(loc="upper left", ncol=2, fontsize=6.9, frameon=True, facecolor="white", edgecolor=BORDER_WARM)
    ax2.set_title("b  当日辐照骤增逾万（NWP 预报精准捕捉，纯历史模型无法看见）", fontsize=8.7, color=INK, fontweight="bold", loc="left", pad=4)
    _save(fig, "fig_p5_q2_maxerr.png")


# 4. P08 bottom-right: fig_p5_q2_strat.png (7.30 x 1.82 in) — 2×3 Cross-Scenario Lines (平稳 vs 剧烈 × 3d/6d/14d)
def make_p8_strat() -> None:
    df = pd.read_csv(PV / "q2_v3" / "cross_2x3_scenarios.csv")
    models = ["RidgeNWP", "LGBMNWP", "RidgeHist", "LGBMHist", "Theta"]
    colors = [SAGE, PLUM, CARAMEL, TERRA, TAUPE]
    markers = ["D", "s", "o", "^", "v"]
    cds = [3, 6, 14]
    x_pos = [0, 1, 2]
    x_lbl = ["小窗\n3 天", "中窗\n6 天", "大窗\n14 天"]

    fig = plt.figure(figsize=(7.30, 1.82), facecolor=CREAM)
    panels = [
        ([0.075, 0.24, 0.405, 0.56], "small", "平稳天气 (8 窗)：6d 吃掉主要增益", (0.08, 1.68)),
        ([0.565, 0.24, 0.405, 0.56], "large", "剧烈天气 (24 窗)：大窗难替预报", (0.20, 1.44)),
    ]
    for rect, wgrp, title, ylim in panels:
        ax = fig.add_axes(rect)
        _style_axes(ax, grid_axis="y")
        for m, col, mk in zip(models, colors, markers):
            ys = [float(df[(df.weather == wgrp) & (df.context_days == cd) & (df.model == m)].mae.iloc[0]) for cd in cds]
            ls = "-" if "NWP" in m else "--"
            lw = 2.0 if m == "RidgeNWP" else 1.45
            ax.plot(x_pos, ys, color=col, marker=mk, markersize=4.1, lw=lw, ls=ls, label=m)
        ax.set_xticks(x_pos, x_lbl, fontsize=6.6, color=INK)
        ax.set_xlim(-0.22, 2.22)
        ax.set_ylim(*ylim)
        ax.set_ylabel("MAE", fontsize=7.5, color=INK, fontweight="bold")
        ax.tick_params(axis="y", labelsize=6.6)
        ax.set_title(title, fontsize=7.9, color=INK, fontweight="bold", loc="left", pad=4)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.995),
               ncol=5, fontsize=6.3, frameon=False, columnspacing=1.1, handlelength=1.8)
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


def make_q2_models_pipeline() -> None:
    """P08 (7.85 x 5.56 in): Detailed 5-model architecture & unified feature Pipeline (warm cream zero-blue)."""
    fig = plt.figure(figsize=(7.85, 5.56), facecolor=CREAM)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=CREAM)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    # Header + 3 legend chips
    ax.text(2.4, 96.1, "第二题：五种预测模型原理与统一 Pipeline",
            ha="left", va="center", fontsize=10.6, fontweight="bold", color=INK)
    legends = [
        (54.8, "纯历史 3 法", lambda cx, cy: icon_gear(ax, cx, cy, s=1.02, color=CARAMEL, fill=CARAMEL_CHIP)),
        (70.5, "天气融合 2 法", lambda cx, cy: icon_sun(ax, cx, cy, s=0.98, color=SAGE)),
        (87.0, "同窗防泄漏", lambda cx, cy: icon_lock(ax, cx, cy, s=0.95, color=PLUM, fill=PLUM_CHIP)),
    ]
    for lx, lbl, dfn in legends:
        w_chip = 13.8 if len(lbl) > 5 else 12.6
        ax.add_patch(FancyBboxPatch((lx - 2.0, 94.0), w_chip, 4.1,
                                    boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=TOP_BG, ec=BORDER_WARM, lw=0.85, zorder=2))
        dfn(lx, 96.05)
        ax.text(lx + 1.65, 96.05, lbl, ha="left", va="center", fontsize=5.75, color=INK, fontweight="bold", zorder=3)

    # Layer 0: Top Inputs (y=77.8..91.2)
    shadow_rbox(ax, 2.4, 77.8, 95.2, 13.4, fc=TOP_BG, ec=BORDER_WARM, lw=1.15, r=1.8)
    pill_badge(ax, 4.4, 88.9, 25.0, 4.0, "① 统一因果输入（预测起点 t）", ec=ESPRESSO, fc="white", fs=7.25)
    ax.text(95.4, 88.9, "严禁读取未来实测功率与 lmd_*", ha="right", va="center", fontsize=5.75, fontweight="bold", color=TERRA)

    # Left input card: history power slice
    shadow_rbox(ax, 4.8, 79.8, 43.8, 7.6, fc="white", ec=CARAMEL, lw=1.0, r=1.2, shadow_dx=0.16, shadow_dy=-0.2)
    icon_doc(ax, 8.2, 83.6, s=1.05, color=CARAMEL, fill=CARAMEL_CHIP)
    ax.text(28.2, 85.1, "历史功率切片  y[t−D·96+1 : t]", ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)
    ax.text(28.2, 81.9, "严格截断至 D ∈ {3, 6, 14} 天（288 / 576 / 1,344 步）", ha="center", va="center", fontsize=5.45, color=SUB)

    # Right input card: known-future NWP
    shadow_rbox(ax, 51.4, 79.8, 43.8, 7.6, fc="white", ec=SAGE, lw=1.0, r=1.2, shadow_dx=0.16, shadow_dy=-0.2)
    icon_cloud(ax, 54.8, 83.6, s=1.05, color=SAGE, fill=SAGE_CHIP)
    ax.text(74.8, 85.1, "次日 7 列 NWP 气象预报", ha="center", va="center", fontsize=6.6, fontweight="bold", color=SAGE)
    ax.text(74.8, 81.9, "总/直辐照、温湿风速风向气压（纯历史分支严格屏蔽）", ha="center", va="center", fontsize=5.35, color=SUB)

    _arrow(ax, 50.0, 77.5, 50.0, 74.0, CARAMEL, 1.35)
    # Orthogonal right-margin bypass arrow for NWP -> Branch B (never crosses Branch A!)
    ax.plot([95.2, 98.6, 98.6], [83.6, 83.6, 37.1], color=SAGE, lw=1.4, ls="-", zorder=6)
    _arrow(ax, 98.6, 37.1, 95.5, 37.1, SAGE, 1.4, zorder=6)

    # Branch A: 3 Pure-History Models (y=46.6..73.6)
    shadow_rbox(ax, 2.4, 46.6, 95.2, 27.0, fc=CARAMEL_BG, ec=CARAMEL, lw=1.25, r=1.9)
    pill_badge(ax, 4.4, 71.3, 39.2, 4.1, "② 分支 A：三种纯历史模型（零未来天气）", ec=CARAMEL, fc="white", fs=7.35)
    ax.text(95.4, 71.3, "仅利用历史功率 y 预测次日 96 步", ha="right", va="center", fontsize=5.75, fontweight="bold", color=CARAMEL)

    # Shared 20-dim feature bar (feeds M1 & M3; M2 takes raw D×96)
    ax.add_patch(FancyBboxPatch((4.8, 64.2), 60.4, 5.2, boxstyle="round,pad=0,rounding_size=1.0",
                                fc="white", ec=CARAMEL, lw=0.9))
    ax.text(35.0, 67.6, "20 维纯历史特征（M1 & M3 共享）", ha="center", va="center", fontsize=6.0, fontweight="bold", color=CARAMEL)
    ax.text(35.0, 65.5, "近 1–3 日滞后 + D 天同刻统计/趋势 + 昼夜/季节谐波 + 步长 lead", ha="center", va="center", fontsize=5.0, color=SUB)

    ax.add_patch(FancyBboxPatch((67.2, 64.2), 28.0, 5.2, boxstyle="round,pad=0,rounding_size=1.0",
                                fc=TAUPE_LIGHT, ec=TAUPE, lw=0.9))
    ax.text(81.2, 67.6, "原始时序窗口（M2 直读）", ha="center", va="center", fontsize=6.0, fontweight="bold", color=INK)
    ax.text(81.2, 65.5, "直接传入最近 D×96 功率序列", ha="center", va="center", fontsize=5.05, color=SUB)

    _arrow(ax, 19.2, 63.9, 19.2, 61.5, CARAMEL, 1.15)
    _arrow(ax, 50.0, 63.9, 50.0, 61.5, TERRA, 1.15)
    _arrow(ax, 81.2, 63.9, 81.2, 61.5, TAUPE, 1.15)

    # 3 Pure-history model cards (left-to-right: M1 RidgeHist, M3 LGBMHist, M2 Theta so arrows stay vertical!)
    pure_cards = [
        (4.8, 28.6, "M1 · RidgeHist", "StandardScaler + L2 岭回归",
         "3 折扩窗 CV 调 α ∈ {0.1..500}", "裁剪 ≥0 · 小窗 3d 纯历史最稳", CARAMEL, CARAMEL_CHIP),
        (35.7, 28.6, "M3 · LGBMHist", "220 棵 L1 梯度提升树",
         "3 折 CV 调叶数 / 学习率 / 最小叶", "裁剪 ≥0 · 6d 最优，14d U 型退化", TERRA, TERRA_BG),
        (66.6, 28.6, "M2 · Theta", "96 步加性季节分解 + 平滑",
         "statsforecast 经典状态外推", "保留原值记负值 · 14d 纯历史冠军", SUB, TAUPE_LIGHT),
    ]
    for cx, cw, title, line1, line2, chip, ec, cfc in pure_cards:
        shadow_rbox(ax, cx, 49.0, cw, 12.2, fc="white", ec=ec, lw=1.05, r=1.25, shadow_dx=0.18, shadow_dy=-0.2)
        ax.text(cx + cw / 2, 58.9, title, ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK)
        ax.text(cx + cw / 2, 55.9, line1, ha="center", va="center", fontsize=5.55, color=ec, fontweight="bold")
        ax.text(cx + cw / 2, 53.5, line2, ha="center", va="center", fontsize=5.05, color=SUB)
        ax.add_patch(FancyBboxPatch((cx + 1.8, 49.9), cw - 3.6, 2.5, boxstyle="round,pad=0,rounding_size=0.65", fc=cfc, ec="none"))
        ax.text(cx + cw / 2, 51.15, chip, ha="center", va="center", fontsize=4.85, fontweight="bold", color=INK)

    # Branch B: 2 Weather-Aware NWP Models (y=17.4..44.2)
    shadow_rbox(ax, 2.4, 17.4, 95.2, 26.8, fc=SAGE_BG, ec=SAGE, lw=1.3, r=1.9)
    pill_badge(ax, 4.4, 41.9, 43.2, 4.1, "③ 分支 B：两种天气融合模型（严格因果 NWP）", ec=SAGE, fc="white", fs=7.35)
    ax.text(95.4, 41.9, "融合历史功率与次日预报，零未来实测", ha="right", va="center", fontsize=5.75, fontweight="bold", color=SAGE)

    # Shared 34-dim feature fusion bar
    ax.add_patch(FancyBboxPatch((4.8, 34.4), 90.4, 5.5, boxstyle="round,pad=0,rounding_size=1.0",
                                fc="white", ec=SAGE, lw=0.95))
    ax.text(50.0, 38.05, "34 维因果融合特征向量（两模型共享）", ha="center", va="center", fontsize=6.1, fontweight="bold", color=SAGE)
    ax.text(50.0, 35.8, "20 维 D 天历史特征  +  7 列次日 NWP  +  当日 NWP 均值/最大/波动  +  D 天历史效率校准（4 项）",
            ha="center", va="center", fontsize=5.15, color=INK)

    _arrow(ax, 27.0, 34.1, 27.0, 31.6, SAGE, 1.2)
    _arrow(ax, 73.0, 34.1, 73.0, 31.6, PLUM, 1.2)

    nwp_cards = [
        (4.8, 43.8, "M4 · RidgeNWP（全场六格冠军 ★）", "StandardScaler + L2 岭回归（稳健线性映射）",
         "训练集内 3 折 CV 自动调 α ∈ {0.1, 1, 10, 100, 500}", "裁剪 ≥0 · 6d 拐点 · 14d 剧烈降 22.8%", SAGE, SAGE_CHIP),
        (51.4, 43.8, "M5 · LGBMNWP（非线性树融合）", "220 棵 L1 梯度提升树（直接优化 MAE 损失）",
         "训练集内 3 折 CV 自动调 num_leaves / lr / min_child", "裁剪 ≥0 · 大窗 14d 紧随冠军 (0.166 / 0.320)", PLUM, PLUM_CHIP),
    ]
    for cx, cw, title, line1, line2, chip, ec, cfc in nwp_cards:
        shadow_rbox(ax, cx, 19.6, cw, 11.7, fc="white", ec=ec, lw=1.1, r=1.25, shadow_dx=0.18, shadow_dy=-0.2)
        ax.text(cx + cw / 2, 29.0, title, ha="center", va="center", fontsize=6.9, fontweight="bold", color=ec)
        ax.text(cx + cw / 2, 26.2, line1, ha="center", va="center", fontsize=5.5, color=INK, fontweight="bold")
        ax.text(cx + cw / 2, 23.9, line2, ha="center", va="center", fontsize=5.0, color=SUB)
        ax.add_patch(FancyBboxPatch((cx + 3.0, 20.5), cw - 6.0, 2.4, boxstyle="round,pad=0,rounding_size=0.65", fc=cfc, ec="none"))
        ax.text(cx + cw / 2, 21.7, chip, ha="center", va="center", fontsize=5.0, fontweight="bold", color=INK)

    # Tiny label beside right bypass arrow
    ax.text(98.6, 61.0, "仅注入分支B", ha="center", va="center", rotation=90, fontsize=4.8,
            color=SAGE, fontweight="bold", zorder=8, bbox=dict(boxstyle="round,pad=0.22", fc=CREAM, ec="none"))

    # Tiny connecting arrows from both branches to bottom output bar
    _arrow(ax, 50.0, 17.1, 50.0, 13.7, ESPRESSO, 1.35)

    # Bottom Output Strip (y=3.4..13.2)
    shadow_rbox(ax, 2.4, 3.4, 95.2, 9.8, fc=PLUM_BG, ec=PLUM, lw=1.25, r=1.8)
    pill_badge(ax, 4.4, 10.9, 34.0, 3.9, "④ 统一 Agentic Workflow 输出", ec=PLUM, fc="white", fs=7.2)
    steps_bot = [
        (5.4, 28.0, "1. 训练集内调参", "仅在 9,481 点内 3 折 CV", CARAMEL_CHIP, CARAMEL),
        (36.0, 28.0, "2. 测试权重冻结", "滚动 32 窗仅滑入新历史", SAGE_CHIP, SAGE),
        (66.6, 28.0, "3. 30 格误差矩阵", "5 方法 × 2×3 场景 MAE/RMSE", PLUM_CHIP, PLUM),
    ]
    for sx, sw, st, sb, sfc, sec in steps_bot:
        ax.add_patch(FancyBboxPatch((sx, 4.9), sw, 4.8, boxstyle="round,pad=0,rounding_size=0.9", fc=sfc, ec=sec, lw=0.85))
        ax.text(sx + sw / 2, 8.15, st, ha="center", va="center", fontsize=6.1, fontweight="bold", color=INK)
        ax.text(sx + sw / 2, 6.05, sb, ha="center", va="center", fontsize=5.0, color=SUB)
    _arrow(ax, 33.7, 7.3, 35.7, 7.3, SUB, 1.1)
    _arrow(ax, 64.3, 7.3, 66.3, 7.3, SUB, 1.1)

    _save(fig, "fig_u_q2_models_pipeline.png")


if __name__ == "__main__":
    make_p5_q1_curve()
    make_q2_pipeline()
    make_q2_models_pipeline()
    make_p8_maxerr()
    make_p8_strat()
    make_q3_eda()
    make_q3_forest()
    make_q3_counter_ceiling()
    make_p14_trans()
    make_p14_alpha_drift()
    print("OK: generated 10 unified warm cream (zero-blue) 300 DPI charts")
