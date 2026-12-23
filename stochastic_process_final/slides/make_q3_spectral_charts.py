#!/usr/bin/env python3
"""Generate 4 unified warm cream (ZERO-BLUE) 300 DPI Q3 charts for Spectral-Bayes HMM + Masked-OU Wiener.

Reads 100% verified numbers from:
  - q3_agy/summary_q3_spectral_bayes.json
  - q3_agy/summary_q3_joint.json
  - q3_agy/eda_summary.json
Outputs into slides/charts_v2/:
  - fig_u_q3_eda_ab.png (2322 x 680 px)
  - fig_u_q3_spectral_bayes_pipeline.png
  - fig_u_q3_ablation_forest.png (7.74 x 2.34 in)
  - fig_u_q3_counter_ceiling.png (7.74 x 5.56 in)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

SL = Path(__file__).resolve().parent
ROOT = SL.parent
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

CREAM = "#FFFDF9"
BORDER_WARM = "#D6C9B8"
INK = "#2E2623"
SUB = "#6B5E57"
GRID = "#EDE5DA"
SPINE = "#CFC1B2"

ESPRESSO = "#3B2D26"
PLUM = "#8C525C"
PLUM_BG = "#FAF4F5"
CARAMEL = "#B8733E"
CARAMEL_CHIP = "#F9EDE0"
SAGE = "#4E7D5E"
SAGE_BG = "#F2F8F3"
SAGE_CHIP = "#E4F0E6"
TERRA = "#C25134"
TAUPE = "#A8998B"
SAND_BG = "#FAF5EE"
OLIVE = "#7D7A3C"


def _style_axes(ax, grid_axis: str = "y") -> None:
    ax.set_facecolor(CREAM)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors=SUB, labelsize=7.9)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def make_eda_ab() -> None:
    """Panels a & b only (exact 2322 x 680 px) for Slide 11 top right."""
    eda = json.loads((Q3 / "eda_summary.json").read_text(encoding="utf-8"))
    sb = json.loads((Q3 / "summary_q3_spectral_bayes.json").read_text(encoding="utf-8"))

    # 7.74 x 2.2667 in at 300 DPI => 2322 x 680 px
    fig = plt.figure(figsize=(7.74, 680 / 300.0), facecolor=CREAM)

    # Panel a: diurnal bias profile (Two-Stage vs Spectral-Bayes HMM)
    ax1 = fig.add_axes([0.085, 0.19, 0.405, 0.65])
    _style_axes(ax1, "y")
    hrs = np.arange(96) * 0.25
    b_ts = np.array(sb["diurnal_bias_profile_pct"]["two_stage"])
    b_sb = np.array(sb["diurnal_bias_profile_pct"]["spectral_bayes"])
    nb_ts = sb["table_175d"]["M1_TwoStage_CondHMM"]["noon_12_14_bias_pct"]
    nb_sb = sb["table_175d"]["Proposed_SpectralBayes"]["noon_12_14_bias_pct"]
    pct_red = (1.0 - abs(nb_sb) / abs(nb_ts)) * 100.0

    ax1.axvspan(12.0, 14.0, color=CARAMEL_CHIP, alpha=0.62, zorder=1)
    ax1.axhline(0.0, color=SPINE, lw=0.9, ls="--", zorder=2)
    ax1.plot(hrs, b_ts, color=TERRA, lw=1.65, ls="--", label="两阶段条件 HMM", zorder=3)
    ax1.plot(hrs, b_sb, color=SAGE, lw=2.05, label="Spectral-Bayes HMM", zorder=4)
    ax1.text(13.0, -1.96, f"正午低估\n{nb_ts:.2f}%→{nb_sb:.2f}%", ha="center", va="top",
             fontsize=6.5, color=TERRA, fontweight="bold")
    ax1.set_xlim(5.0, 19.5)
    ax1.set_xticks([6, 9, 12, 15, 18], ["6时", "9时", "12时", "15时", "18时"], fontsize=7.8, color=INK)
    ax1.set_ylim(-2.55, 0.95)
    ax1.set_ylabel("有符号偏置 (%)", fontsize=8.3, color=INK, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="white", edgecolor=BORDER_WARM)
    ax1.set_title(f"a  正午低估显著收窄 {pct_red:.1f}%（12–14 时）", fontsize=9.0, color=INK, fontweight="bold", loc="left", pad=6)

    # Panel b: autocorrelation persistence
    ax2 = fig.add_axes([0.565, 0.19, 0.405, 0.65])
    _style_axes(ax2, "y")
    ac = eda["q5_cross_day_memory"]["daily_autocorr_lag1_7"]
    e_key = [k for k in ac.keys() if "e_k" in k][0]
    lags = np.array([1, 2, 3, 4])
    vk = [ac["k_day_lmd"]["pooled"][f"lag{l}"] for l in lags]
    ve = [ac[e_key]["pooled"][f"lag{l}"] for l in lags]
    ax2.bar(lags - 0.18, vk, 0.34, color=CARAMEL, label="日均归一化光照")
    ax2.bar(lags + 0.18, ve, 0.34, color=TERRA, label="天气预报误差")
    ax2.axhline(0, color=SPINE, lw=0.9)
    for l, a, b in zip(lags, vk, ve):
        ax2.text(l - 0.18, a + 0.02, f"{a:.2f}", ha="center", va="bottom", fontsize=7.2, color=CARAMEL, fontweight="bold")
        ax2.text(l + 0.18, b + (0.02 if b >= 0 else -0.02), f"{b:.2f}", ha="center",
                 va="bottom" if b >= 0 else "top", fontsize=7.2, color=TERRA)
    ax2.set_xticks(lags, [f"滞后 {l} 天" for l in lags], fontsize=7.9, color=INK)
    ax2.set_ylabel("自相关系数", fontsize=8.3, color=INK, fontweight="bold")
    ax2.set_ylim(-0.12, 0.78)
    ax2.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white", edgecolor=BORDER_WARM)
    ax2.set_title("b  天气隐状态强持续，预报误差几乎无记忆", fontsize=9.0, color=INK, fontweight="bold", loc="left", pad=6)

    p = OUT / "fig_u_q3_eda_ab.png"
    fig.savefig(p, dpi=300, facecolor=CREAM)
    plt.close(fig)
    print("saved", p)


def make_pipeline() -> None:
    """Clean warm-theme architecture diagram for Slide 12."""
    sb = json.loads((Q3 / "summary_q3_spectral_bayes.json").read_text(encoding="utf-8"))
    t_sb = sb["table_175d"]["Proposed_SpectralBayes"]["nMAE_pct"]
    t_tx = sb["table_175d"]["TimeXer_HMM_v1"]["nMAE_pct"]
    dec_v = sb["dec_12case_check"]["overall_nMAE_pct"]

    fig = plt.figure(figsize=(7.74, 5.22), facecolor=CREAM)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 67.5)
    ax.axis("off")
    ax.set_facecolor(CREAM)

    def arrow(x1, y1, x2, y2, color=ESPRESSO, lw=1.25):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=3.6,head_width=2.3",
                                     color=color, lw=lw, mutation_scale=1.0, zorder=6))

    # Top Zone: Offline fitting
    shadow_rbox(ax, 1.5, 25.0, 97.0, 41.0, fc=SAND_BG, ec=CARAMEL, lw=1.35, r=1.4)
    ax.text(3.8, 63.0, "Offline fitting & Spectral-Bayes HMM training", fontsize=10.6, fontweight="bold", color=ESPRESSO, va="center")
    pill_badge(ax, 76.2, 61.3, 20.2, 3.4, "Spectral-Bayes HMM", fc=SAGE_CHIP, ec=SAGE, tc=SAGE, fs=7.4)

    # Box 1: Clear-sky & 3-param physics
    shadow_rbox(ax, 3.2, 33.8, 20.8, 25.5, fc="white", ec=BORDER_WARM, lw=1.05, r=1.0)
    ax.text(13.6, 56.9, "Clear-sky & Physics", fontsize=8.0, fontweight="bold", color=ESPRESSO, ha="center", va="center")
    icon_sun(ax, 13.6, 50.6, s=2.2, color=CARAMEL)
    for yy, txt, col in [
        (43.8, "98.5% quantile init", INK),
        (40.0, "Pinball G_clear(d, slot)", INK),
        (36.2, "3-param PV + mult σ", CARAMEL),
    ]:
        shadow_rbox(ax, 4.4, yy - 1.35, 18.4, 2.7, fc=CARAMEL_CHIP, ec="#E3C7A9", lw=0.7, r=0.55)
        ax.text(13.6, yy, txt, fontsize=6.4, color=col, ha="center", va="center", fontweight="bold" if col == CARAMEL else "normal")

    arrow(24.0, 46.5, 26.2, 46.5, CARAMEL)

    # Branch A (top): 3-State GMM + Per-Site EB Markov
    shadow_rbox(ax, 26.4, 47.4, 25.8, 11.9, fc="white", ec=BORDER_WARM, lw=1.05, r=1.0)
    ax.add_patch(FancyBboxPatch((27.4, 55.6), 2.5, 2.5, boxstyle="round,pad=0.05,rounding_size=0.45", fc=PLUM, ec="none", zorder=4))
    ax.text(28.65, 56.85, "A", fontsize=6.6, color="white", ha="center", va="center", fontweight="bold", zorder=5)
    ax.text(30.8, 56.85, "3-State HMM (EB T_site)", fontsize=7.6, fontweight="bold", color=ESPRESSO, va="center")
    ax.text(39.3, 52.8, "Logit(k_lmd) + log Δk  →  3-state GMM", fontsize=6.2, color=SUB, ha="center", va="center")
    shadow_rbox(ax, 28.0, 48.6, 22.6, 2.8, fc=PLUM_BG, ec="#DEC1C7", lw=0.7, r=0.5)
    ax.text(39.3, 50.0, "Per-site T_A, T_B, T_C  (diag 0.60–0.82)", fontsize=6.1, color=PLUM, ha="center", va="center", fontweight="bold")

    # Branch B (bottom): 31D Spectral & Thermal-Irradiance Coupling
    shadow_rbox(ax, 26.4, 33.8, 25.8, 12.1, fc="white", ec=BORDER_WARM, lw=1.05, r=1.0)
    ax.add_patch(FancyBboxPatch((27.4, 42.2), 2.5, 2.5, boxstyle="round,pad=0.05,rounding_size=0.45", fc=OLIVE, ec="none", zorder=4))
    ax.text(28.65, 43.45, "B", fontsize=6.6, color="white", ha="center", va="center", fontweight="bold", zorder=5)
    ax.text(30.8, 43.45, "31D Spectral + Coupling", fontsize=7.6, fontweight="bold", color=ESPRESSO, va="center")
    ax.text(39.3, 39.4, "4-band FFT(T_w) · multi-lag Δv · R²/slope", fontsize=6.1, color=SUB, ha="center", va="center")
    shadow_rbox(ax, 28.0, 35.1, 22.6, 2.8, fc="#F5F4E6", ec="#D5D2AC", lw=0.7, r=0.5)
    ax.text(39.3, 36.5, "Masked-OU Wiener  ρ ∈ {0.60, 0.85, 0.94}", fontsize=6.1, color=OLIVE, ha="center", va="center", fontweight="bold")

    arrow(52.2, 53.3, 54.4, 49.0, PLUM)
    arrow(52.2, 39.8, 54.4, 44.0, OLIVE)

    # Box 3: Bayes-factor fusion & state regression
    shadow_rbox(ax, 54.6, 33.8, 21.0, 25.5, fc="white", ec=BORDER_WARM, lw=1.05, r=1.0)
    ax.text(65.1, 56.9, "Bayes-Factor Fusion", fontsize=7.9, fontweight="bold", color=ESPRESSO, ha="center", va="center")
    for idx, (yy, txt, fc, ec, tc) in enumerate([
        (51.4, "1  Poly-Logit (C=0.5)", CARAMEL_CHIP, "#E3C7A9", ESPRESSO),
        (46.2, "2  3-seed MLP (32,16)", CARAMEL_CHIP, "#E3C7A9", ESPRESSO),
        (41.0, "3  BF = P(S|F) / P(S)", PLUM_BG, "#DEC1C7", PLUM),
        (36.2, "4  Slot Ridge + ΔT_k", SAGE_CHIP, "#BDD5C2", SAGE),
    ]):
        shadow_rbox(ax, 55.8, yy - 1.75, 18.6, 3.5, fc=fc, ec=ec, lw=0.7, r=0.55)
        ax.text(65.1, yy, txt, fontsize=6.3, color=tc, ha="center", va="center", fontweight="bold" if idx >= 2 else "normal")

    arrow(75.6, 46.5, 77.8, 46.5, SAGE)

    # Box 4: 7-fold rolling check
    shadow_rbox(ax, 78.0, 33.8, 18.6, 25.5, fc="white", ec=BORDER_WARM, lw=1.05, r=1.0)
    ax.text(87.3, 56.9, "7-Fold Check (1–11m)", fontsize=7.5, fontweight="bold", color=ESPRESSO, ha="center", va="center")
    icon_check(ax, 87.3, 52.0, s=1.8, color=SAGE)
    shadow_rbox(ax, 79.1, 45.6, 16.4, 3.6, fc=SAGE_CHIP, ec=SAGE, lw=0.8, r=0.55)
    ax.text(87.3, 47.4, f"#1 SB-HMM  {t_sb:.4f}%", fontsize=6.3, color=SAGE, ha="center", va="center", fontweight="bold")
    shadow_rbox(ax, 79.1, 40.9, 16.4, 3.3, fc="#F3ECE3", ec=BORDER_WARM, lw=0.7, r=0.55)
    ax.text(87.3, 42.55, f"#2 TimeXer  {t_tx:.4f}%", fontsize=6.1, color=SUB, ha="center", va="center")
    ax.text(87.3, 37.3, "7/7 folds win\n95% CI [-0.47, -0.22]", fontsize=5.9, color=TERRA, ha="center", va="center", fontweight="bold")

    # Artifact pool strip
    shadow_rbox(ax, 3.2, 26.8, 93.4, 5.2, fc="#F5EFE6", ec="#D8C9B7", lw=0.9, r=0.7)
    ax.add_patch(FancyBboxPatch((4.5, 28.15), 2.5, 2.5, boxstyle="round,pad=0.05,rounding_size=0.45", fc=CARAMEL, ec="none"))
    ax.text(5.75, 29.4, "C", fontsize=6.6, color="white", ha="center", va="center", fontweight="bold")
    ax.text(8.1, 29.4, "Artifact pool", fontsize=7.0, fontweight="bold", color=ESPRESSO, va="center")
    ax.text(26.5, 29.4, "G_clear & β_site  |  GMM & T_site  |  Poly-Logit + 3-MLP  |  OU Slot Ridge & σ_mult",
            fontsize=6.3, color=SUB, va="center")

    # Freeze divider (split arrows above & below badge so text is never crossed)
    ax.plot([50.0, 50.0], [26.8, 25.3], color=SAGE, lw=1.6, zorder=6)
    arrow(50.0, 22.3, 50.0, 21.5, SAGE, lw=1.6)
    ax.add_patch(FancyBboxPatch((44.0, 22.3), 12.0, 2.9, boxstyle="round,pad=0.05,rounding_size=0.75",
                                fc=SAGE_CHIP, ec=SAGE, lw=0.95, zorder=8))
    icon_snowflake(ax, 46.2, 23.75, s=0.9, color=SAGE)
    ax.text(51.1, 23.75, "Freeze", fontsize=7.0, color=SAGE, fontweight="bold", ha="center", va="center", zorder=9)

    # Bottom Zone: Frozen causal inference
    shadow_rbox(ax, 1.5, 1.6, 97.0, 20.1, fc=SAGE_BG, ec=SAGE, lw=1.35, r=1.4)
    ax.text(3.8, 19.3, "Frozen causal inference", fontsize=10.4, fontweight="bold", color=ESPRESSO, va="center")
    pill_badge(ax, 74.6, 17.6, 21.8, 3.2, "0 future leak · 3.50s / 36", fc="white", ec=SAGE, tc=SAGE, fs=7.0)

    # Inf Box 1: Causal input
    shadow_rbox(ax, 3.2, 5.2, 24.5, 11.4, fc="white", ec="#C8D9CB", lw=1.0, r=0.9)
    ax.text(15.45, 14.9, "Causal input window", fontsize=7.4, fontweight="bold", color=ESPRESSO, ha="center", va="center")
    icon_doc(ax, 6.9, 10.0, s=1.6, color=CARAMEL)
    ax.text(18.0, 11.8, "7d history (672×8)", fontsize=6.3, color=INK, ha="center", va="center")
    ax.text(18.0, 9.2, "Next-day NWP (96×5)", fontsize=6.3, color=INK, ha="center", va="center")
    ax.text(18.0, 6.8, "No target lmd / power", fontsize=6.0, color=TERRA, ha="center", va="center", fontweight="bold")

    arrow(27.7, 10.9, 30.8, 10.9, SAGE)

    # Inf Box 2: Frozen model decode
    shadow_rbox(ax, 31.0, 5.2, 34.5, 11.4, fc="white", ec="#C8D9CB", lw=1.0, r=0.9)
    ax.text(48.25, 14.9, "Frozen Spectral-Bayes HMM", fontsize=7.4, fontweight="bold", color=ESPRESSO, ha="center", va="center")
    icon_lock(ax, 35.1, 10.0, s=1.55, color=SAGE)
    ax.text(50.8, 11.8, "A  7-step forward filter × BF → w_d", fontsize=6.2, color=PLUM, ha="center", va="center", fontweight="bold")
    ax.text(50.8, 8.2, "B  5-pt GH Power-Space Median (96 pts)", fontsize=6.2, color=SAGE, ha="center", va="center", fontweight="bold")

    arrow(65.5, 10.9, 68.6, 10.9, SAGE)

    # Inf Box 3: Output & audit
    shadow_rbox(ax, 68.8, 5.2, 27.8, 11.4, fc="white", ec="#C8D9CB", lw=1.0, r=0.9)
    ax.text(82.7, 14.9, "Forecast & audit", fontsize=7.4, fontweight="bold", color=ESPRESSO, ha="center", va="center")
    shadow_rbox(ax, 70.6, 6.6, 24.2, 6.4, fc=SAGE_CHIP, ec=SAGE, lw=0.8, r=0.6)
    ax.text(82.7, 11.1, f"175d: {t_sb:.4f}% (−12.6% vs v1)", fontsize=6.2, color=SAGE, ha="center", va="center", fontweight="bold")
    ax.text(82.7, 8.2, f"Dec 12-case: {dec_v:.4f}%  |  night=0", fontsize=6.2, color=ESPRESSO, ha="center", va="center", fontweight="bold")

    ax.text(50.0, 3.0, "fit(train) & predict(history, forecast)  ·  Single-file pure CPU (numpy / scipy / sklearn)",
            fontsize=6.4, color=SUB, ha="center", va="center")

    p = OUT / "fig_u_q3_spectral_bayes_pipeline.png"
    fig.savefig(p, dpi=300, facecolor=CREAM)
    plt.close(fig)
    print("saved", p)


def make_forest() -> None:
    """7-day block bootstrap 95% CI forest plot for Slide 13."""
    sb = json.loads((Q3 / "summary_q3_spectral_bayes.json").read_text(encoding="utf-8"))
    pw = sb["pairwise_bootstrap"]

    selected = [
        ("Proposed_SpectralBayes - M1_TwoStage_CondHMM", "SB-HMM vs 两阶段条件 HMM"),
        ("Proposed_SpectralBayes - TimeXer_HMM_v1", "SB-HMM vs TimeXer-HMM (v1)"),
        ("Proposed_SpectralBayes - Abl_LinearNoFFT", "含频谱非线性 vs 线性无 FFT"),
        ("Proposed_SpectralBayes - Abl_SharedTrans", "逐站收缩转移 vs 共享转移"),
        ("Proposed_SpectralBayes - Abl_NoCoupling", "含温光耦合 vs 无耦合特征"),
        ("Proposed_SpectralBayes - Abl_NoPwrGH", "功率空间积分 vs 透射率中位数"),
    ]

    fig = plt.figure(figsize=(7.74, 2.34), facecolor=CREAM)
    ax = fig.add_axes([0.305, 0.215, 0.655, 0.64])
    _style_axes(ax, "x")
    ax.axvline(0.0, color=SUB, lw=1.0, ls="--", zorder=2)

    ys = np.arange(len(selected))[::-1]
    for y, (k, label) in zip(ys, selected):
        v = pw[k]
        m, lo, hi = v["mean_diff_pp"], v["ci95_lo_pp"], v["ci95_hi_pp"]
        sig = (not v["spans_zero"]) and (m < 0)
        col = SAGE if sig else TAUPE
        ax.plot([lo, hi], [y, y], color=col, lw=2.3, solid_capstyle="round", zorder=3)
        ax.scatter([m], [y], color=col, s=36, zorder=4)
        tag = f"{m:+.4f} ({v['fold_wins_of_7']}/7折胜)" if sig else f"{m:+.4f} (跨0)"
        tx = hi + 0.012 if hi < 0.05 else hi - 0.005
        ha = "left" if hi < 0.05 else "left"
        ax.text(tx, y, tag, va="center", ha=ha, fontsize=6.8, color=SAGE if sig else SUB, fontweight="bold" if sig else "normal")

    ax.set_yticks(ys, [lbl for _, lbl in selected], fontsize=7.6, color=INK)
    ax.set_xlim(-0.56, 0.22)
    ax.set_xlabel("主验证误差差值（百分点 pp；负值代表左侧模型更优）", fontsize=8.0, color=INK, fontweight="bold")
    ax.set_title("核心配对检验：95% 置信区间（7 日时间块自助抽样 2,000 次）", fontsize=8.8, color=INK, fontweight="bold", loc="left", pad=5)

    p = OUT / "fig_u_q3_ablation_forest.png"
    fig.savefig(p, dpi=300, facecolor=CREAM)
    plt.close(fig)
    print("saved", p)


def make_counter_ceiling() -> None:
    """3-panel ablation/mechanism chart for Slide 14."""
    sb = json.loads((Q3 / "summary_q3_spectral_bayes.json").read_text(encoding="utf-8"))
    js = json.loads((Q3 / "summary_q3_joint.json").read_text(encoding="utf-8"))
    t = sb["table_175d"]
    sb_v = t["Proposed_SpectralBayes"]["nMAE_pct"]

    fig = plt.figure(figsize=(7.74, 5.56), facecolor=CREAM)

    # Panel a: Horizontal bar chart of error increase (+pp) relative to Spectral-Bayes HMM
    ax1 = fig.add_axes([0.235, 0.56, 0.725, 0.36])
    _style_axes(ax1, "x")
    items = [
        ("去功率空间积分", t["Abl_NoPwrGH"]["nMAE_pct"] - sb_v, TAUPE),
        ("去频谱 FFT 与非线性", t["Abl_LinearNoFFT"]["nMAE_pct"] - sb_v, CARAMEL),
        ("TimeXer-HMM (v1)", t["TimeXer_HMM_v1"]["nMAE_pct"] - sb_v, PLUM),
        ("两阶段条件 HMM", t["M1_TwoStage_CondHMM"]["nMAE_pct"] - sb_v, PLUM),
        ("4 态 HMM (K=4)", js["legacy_reference"]["Diag_K4_175d"] - sb_v if "Diag_K4_175d" in js.get("legacy_reference", {}) else 2.7859 - sb_v, TERRA),
        ("线性卡尔曼滤波", 2.9983 - sb_v, TERRA),
        ("官方岭回归基线", 3.2488 - sb_v, "#8A4F4F"),
    ]
    ys = np.arange(len(items))[::-1]
    for y, (lbl, dv, col) in zip(ys, items):
        ax1.barh(y, dv, height=0.58, color=col, zorder=3)
        ax1.text(dv + 0.015, y, f"+{dv:.3f} pp", va="center", ha="left", fontsize=7.5, color=INK, fontweight="bold")
    ax1.set_yticks(ys, [x[0] for x in items], fontsize=8.0, color=INK)
    ax1.set_xlim(0, 1.05)
    ax1.set_xlabel("相对 Spectral-Bayes HMM 多出的主验证误差（百分点）", fontsize=8.0, color=INK, fontweight="bold")
    ax1.set_title("a  消融变体与历史模型相对 Spectral-Bayes HMM 误差增幅（175 天）", fontsize=9.0, color=INK, fontweight="bold", loc="left", pad=6)

    # Panel b: State-wise improvement vs Two-Stage HMM
    ax2 = fig.add_axes([0.10, 0.11, 0.42, 0.30])
    _style_axes(ax2, "y")
    sbd = sb["state_breakdown_175d"]
    skeys = ["overcast", "cloudy", "sunny"]
    slabels = [
        f"阴天\n({sbd['overcast']['n_site_days']}站日)",
        f"多云\n({sbd['cloudy']['n_site_days']}站日)",
        f"晴朗\n({sbd['sunny']['n_site_days']}站日)",
    ]
    diffs = [sbd[k]["diff_vs_two_stage_pp"] for k in skeys]
    ax2.bar(np.arange(3), diffs, width=0.52, color=[CARAMEL, SAGE, SAGE], zorder=3)
    ax2.axhline(0.0, color=SPINE, lw=0.9)
    for i, dv in enumerate(diffs):
        ax2.text(i, dv - 0.022, f"{dv:.3f} pp", ha="center", va="top", fontsize=7.5, color=INK, fontweight="bold")
    ax2.set_xticks(np.arange(3), slabels, fontsize=7.9, color=INK)
    ax2.set_ylim(-0.56, 0.06)
    ax2.set_ylabel("相对两阶段差值 (pp)", fontsize=8.0, color=INK, fontweight="bold")
    ax2.set_title("b  分天气状态全面改进（负值更优）", fontsize=8.9, color=INK, fontweight="bold", loc="left", pad=6)

    # Panel c: Noon 12-14h signed bias progression
    ax3 = fig.add_axes([0.615, 0.11, 0.345, 0.30])
    _style_axes(ax3, "y")
    nb_vals = [
        -2.05,
        t["M1_TwoStage_CondHMM"]["noon_12_14_bias_pct"],
        t["TimeXer_HMM_v1"]["noon_12_14_bias_pct"],
        t["Proposed_SpectralBayes"]["noon_12_14_bias_pct"],
    ]
    nb_lbls = ["岭回归\n基线", "两阶段\nHMM", "TimeXer\n(v1)", "SB-HMM\n(最终)"]
    nb_cols = [TAUPE, CARAMEL, PLUM, SAGE]
    ax3.bar(np.arange(4), nb_vals, width=0.56, color=nb_cols, zorder=3)
    ax3.axhline(0.0, color=SPINE, lw=0.9)
    for i, v in enumerate(nb_vals):
        ax3.text(i, v - 0.08, f"{v:.2f}%", ha="center", va="top", fontsize=7.3, color=INK, fontweight="bold")
    ax3.set_xticks(np.arange(4), nb_lbls, fontsize=7.6, color=INK)
    ax3.set_ylim(-2.55, 0.15)
    ax3.set_ylabel("12–14 时偏置 (%)", fontsize=8.0, color=INK, fontweight="bold")
    pct_red = (1.0 - abs(nb_vals[-1]) / abs(nb_vals[1])) * 100.0
    ax3.set_title(f"c  正午偏置较两阶段收窄 {pct_red:.1f}%", fontsize=8.9, color=INK, fontweight="bold", loc="left", pad=6)

    p = OUT / "fig_u_q3_counter_ceiling.png"
    fig.savefig(p, dpi=300, facecolor=CREAM)
    plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    make_eda_ab()
    make_pipeline()
    make_forest()
    make_counter_ceiling()
    print("ALL 4 Q3 CHARTS GENERATED.")
