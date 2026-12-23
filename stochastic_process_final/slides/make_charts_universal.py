#!/usr/bin/env python3
"""Generate 6 clean, universal-terminology journal-style charts for the AI + Stochastic Processes audience.

Replaces internal project codes (A1-A6, B0-B3, D4, P_phys_3p, KF_OU, Diag_T_pool, etc.)
with standard AI and stochastic process terminology while reading 100% verified numbers
directly from q3_agy/*.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np

plt.style.use(r"C:\Users\asus\.gemini\config\tools\slide_kit\themes\academic_slide.mplstyle")
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "savefig.bbox": "standard",
    "savefig.pad_inches": 0.0,
})

SL = Path(__file__).resolve().parent
ROOT = SL.parent
Q3 = ROOT / "q3_agy"
OUT = SL / "charts_v2"
OUT.mkdir(exist_ok=True)

NAVY = "#0A2F5C"
BLUE = "#005BAC"
BLUE_PALE = "#EAF2FB"
GREEN = "#157355"
GREEN_PALE = "#ECF7F3"
RED = "#C84B31"
RED_PALE = "#FDF2EF"
AMBER = "#B4690E"
SLATE = "#1E293B"
MUTED = "#6E7F96"
GRAY_BAR = "#9EB2C4"
GRID = "#E2E8F0"


def save_exact(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, dpi=300, facecolor="white", bbox_inches=None, pad_inches=0)
    plt.close(fig)


# 1. fig_u_q1_workflow.png (5.45 x 3.86 in)
def make_q1_workflow() -> None:
    fig = plt.figure(figsize=(5.45, 3.86), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def sec_box(x, y, w, h, label, color=NAVY):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0",
                                    facecolor="#FAFCFE", edgecolor="#CBD5E1", lw=0.75, ls="--"))
        ax.text(x + 1.4, y + h - 2.3, label, ha="left", va="center",
                fontsize=6.9, fontweight="bold", color=color,
                bbox=dict(boxstyle="square,pad=0.18", fc="white", ec="none"))

    def arrow(x1, y1, x2, y2, color="#475569", lw=0.9):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle="-|>,head_length=3.5,head_width=2.1",
                                     color=color, lw=lw, mutation_scale=1.0))

    ax.text(2.5, 96.3, "第一题：时间序列滚动预测实验流程（仅用历史功率）",
            ha="left", va="center", fontsize=8.4, fontweight="bold", color=NAVY)
    ax.plot([2.5, 97.5], [93.2, 93.2], color=NAVY, lw=1.0)

    # Layer A
    sec_box(2.5, 65.5, 95.0, 25.2, "A  数据清洗与按时间顺序切分（每 15 分钟采样，零插值）", NAVY)
    for x0, w0, title, sub, ec, fc in [
        (5.0, 26.5, "单站原始序列", "28,896 条记录 · 含缺口", "#64748B", "white"),
        (38.4, 27.5, "保留最后连续段", "15,802 点（约 165 天）", NAVY, "white"),
        (72.8, 22.2, "自回归输入输出", "过去 7 天 → 次日 96 点", "#64748B", "#F1F5F9"),
    ]:
        ax.add_patch(FancyBboxPatch((x0, 77.2), w0, 9.2, boxstyle="square,pad=0",
                                    facecolor=fc, edgecolor=ec, lw=0.85))
        ax.text(x0 + w0 / 2, 83.2, title, ha="center", va="center", fontsize=6.8, fontweight="bold", color=NAVY)
        ax.text(x0 + w0 / 2, 79.6, sub, ha="center", va="center", fontsize=5.7, color=MUTED)
    arrow(32.0, 81.8, 37.8, 81.8, NAVY)
    arrow(66.4, 81.8, 72.2, 81.8, NAVY)

    bar_x, bar_y, bar_w, bar_h = 5.0, 69.2, 90.0, 5.2
    for off, frac, fc, lbl in [
        (0.0, 0.60, NAVY, "训练集  60%（9,481 点 / 91 个滚动窗调参）"),
        (0.60, 0.20, BLUE, "验证 20%（32 窗）"),
        (0.80, 0.20, GREEN, "测试 20%（32 窗）"),
    ]:
        ax.add_patch(FancyBboxPatch((bar_x + bar_w * off, bar_y), bar_w * frac, bar_h,
                                    boxstyle="square,pad=0", facecolor=fc, edgecolor="white", lw=0.9))
        ax.text(bar_x + bar_w * (off + frac / 2), bar_y + bar_h / 2, lbl,
                ha="center", va="center", fontsize=5.9, fontweight="bold", color="white")
    ax.text(5.0, 67.2, "验证集选定最优模型后，测试期参数严格冻结", ha="left", va="center", fontsize=5.3, color=MUTED)
    ax.text(95.0, 67.2, "误差基准：训练集峰值 5.126", ha="right", va="center", fontsize=5.3, color=MUTED)
    arrow(50.0, 65.3, 50.0, 61.3, NAVY, 1.0)

    # Layer B
    sec_box(2.5, 29.0, 95.0, 32.0, "B  三类基线预测模型（输入完全相同，无未来天气信息）", NAVY)
    cw, ch, cy = 28.6, 25.0, 31.2
    xs = [5.0, 35.7, 66.4]

    # Card 1: Persistence
    ax.add_patch(FancyBboxPatch((xs[0], cy), cw, ch, boxstyle="square,pad=0",
                                facecolor="white", edgecolor="#94A3B8", lw=0.85))
    ax.plot([xs[0], xs[0] + cw], [cy + ch, cy + ch], color=GREEN, lw=2.2)
    ax.text(xs[0] + cw / 2, cy + ch - 3.6, "昨日重放基准", ha="center", va="center", fontsize=7.6, fontweight="bold", color=GREEN)
    ax.text(xs[0] + cw / 2, cy + ch - 6.8, "SeasonalNaive", ha="center", va="center", fontsize=5.7, color=MUTED)
    tx = np.linspace(0, 1, 30)
    bell = np.sin(np.pi * tx) ** 1.6
    ax.plot(xs[0] + 2.8 + tx * 8.2, cy + 9.8 + bell * 6.2, color="#64748B", lw=1.2)
    ax.plot(xs[0] + 17.6 + tx * 8.2, cy + 9.8 + bell * 6.2, color=GREEN, lw=1.3, ls="--")
    arrow(xs[0] + 11.7, cy + 12.6, xs[0] + 16.9, cy + 12.6, GREEN)
    ax.text(xs[0] + cw / 2, cy + 6.6, "昨日同刻曲线 → 今日预测", ha="center", va="center", fontsize=5.4, color=MUTED)
    ax.text(xs[0] + cw / 2, cy + 3.0, "零参数周期持续性假设", ha="center", va="center", fontsize=5.6, color=SLATE)

    # Card 2: Ridge
    ax.add_patch(FancyBboxPatch((xs[1], cy), cw, ch, boxstyle="square,pad=0",
                                facecolor="white", edgecolor=BLUE, lw=1.05))
    ax.plot([xs[1], xs[1] + cw], [cy + ch, cy + ch], color=BLUE, lw=2.2)
    ax.text(xs[1] + cw / 2, cy + ch - 3.6, "正则化线性回归", ha="center", va="center", fontsize=7.6, fontweight="bold", color=BLUE)
    ax.text(xs[1] + cw / 2, cy + ch - 6.8, "AutoRidge（双料第一）", ha="center", va="center", fontsize=5.7, color=BLUE)
    for iy in [cy + 15.8, cy + 12.8, cy + 9.8]:
        ax.add_patch(plt.Circle((xs[1] + 5.8, iy), 1.0, facecolor="white", edgecolor=NAVY, lw=0.9))
        ax.plot([xs[1] + 6.85, xs[1] + 15.1], [iy, cy + 12.8], color="#475569", lw=0.8)
    ax.add_patch(plt.Circle((xs[1] + 16.8, cy + 12.8), 1.85, facecolor=BLUE_PALE, edgecolor=BLUE, lw=1.0))
    ax.text(xs[1] + 16.8, cy + 12.8, "Σ", ha="center", va="center", fontsize=7.5, color=BLUE, fontweight="bold")
    arrow(xs[1] + 18.9, cy + 12.8, xs[1] + 24.4, cy + 12.8, BLUE, 1.0)
    ax.text(xs[1] + 25.0, cy + 14.3, "ŷ", ha="center", va="center", fontsize=6.6, color=NAVY, fontweight="bold")
    ax.text(xs[1] + cw / 2, cy + 6.6, "滞后特征加权 + " + r"$L_2$" + " 正则", ha="center", va="center", fontsize=5.3, color=MUTED)
    ax.text(xs[1] + cw / 2, cy + 3.0, "滞后 96 步 · 惩罚系数 4.56", ha="center", va="center", fontsize=5.6, color=SLATE)

    # Card 3: GBDT
    ax.add_patch(FancyBboxPatch((xs[2], cy), cw, ch, boxstyle="square,pad=0",
                                facecolor="white", edgecolor="#94A3B8", lw=0.85))
    ax.plot([xs[2], xs[2] + cw], [cy + ch, cy + ch], color=RED, lw=2.2)
    ax.text(xs[2] + cw / 2, cy + ch - 3.6, "梯度提升决策树", ha="center", va="center", fontsize=7.6, fontweight="bold", color=RED)
    ax.text(xs[2] + cw / 2, cy + ch - 6.8, "AutoLGBM（树模型对照）", ha="center", va="center", fontsize=5.7, color=MUTED)
    for k, tx0 in enumerate([xs[2] + 5.2, xs[2] + 14.3, xs[2] + 23.4]):
        ax.plot([tx0, tx0 - 2.3], [cy + 15.0, cy + 10.4], color="#475569", lw=0.9)
        ax.plot([tx0, tx0 + 2.3], [cy + 15.0, cy + 10.4], color="#475569", lw=0.9)
        ax.add_patch(plt.Circle((tx0, cy + 15.0), 1.0, facecolor=RED_PALE, edgecolor=RED, lw=0.85))
        ax.add_patch(plt.Circle((tx0 - 2.3, cy + 10.4), 0.85, facecolor="white", edgecolor="#475569", lw=0.8))
        ax.add_patch(plt.Circle((tx0 + 2.3, cy + 10.4), 0.85, facecolor="white", edgecolor="#475569", lw=0.8))
        if k < 2:
            ax.text(tx0 + 4.55, cy + 12.7, "+", ha="center", va="center", fontsize=8.0, color=RED, fontweight="bold")
    ax.text(xs[2] + cw / 2, cy + 6.6, "80 棵双叶树逐轮拟合残差", ha="center", va="center", fontsize=5.3, color=MUTED)
    ax.text(xs[2] + cw / 2, cy + 3.0, "默认未限制输出 ≥ 0", ha="center", va="center", fontsize=5.6, color=RED)

    arrow(50.0, 28.8, 50.0, 24.8, NAVY, 1.0)

    # Layer C
    sec_box(2.5, 4.0, 95.0, 20.5, "C  防泄漏滚动评测与指标统计", NAVY)
    for idx, (bx0, stitle, sdesc, fc, ec) in enumerate([
        (5.0, "1. 训练调参", "91 窗内层验证\n自动搜索超参数", "#F1F5F9", "#64748B"),
        (28.5, "2. 验证选型", "32 窗按 MAE 排序\n岭回归排第 1", BLUE_PALE, BLUE),
        (52.0, "3. 冻结前移", "参数锁定不再重训\n逐日向前滚动", GREEN_PALE, GREEN),
        (75.5, "4. 统一计分", "MAE 与 RMSE\n评估测试 32 窗", "#FEF6E7", AMBER),
    ]):
        ax.add_patch(FancyBboxPatch((bx0, 6.7), 19.5, 12.5, boxstyle="square,pad=0",
                                    facecolor=fc, edgecolor=ec, lw=0.85))
        ax.text(bx0 + 9.75, 16.0, stitle, ha="center", va="center", fontsize=6.6, fontweight="bold", color=NAVY)
        ax.text(bx0 + 9.75, 10.6, sdesc, ha="center", va="center", fontsize=5.6, color=SLATE, linespacing=1.35)
        if idx < 3:
            arrow(bx0 + 19.9, 13.0, bx0 + 23.1, 13.0, "#475569", 0.85)

    save_exact(fig, "fig_u_q1_workflow.png")


# 2. fig_u_q3_eda.png (7.37 x 4.26 in)
def make_q3_eda() -> None:
    eda = json.loads((Q3 / "eda_summary.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(7.37, 4.26), facecolor="white")

    # (a) Physical model vs GBDT
    ax1 = fig.add_axes([0.09, 0.56, 0.37, 0.34])
    sites = ["电站 A\n(8 MW)", "电站 B\n(15 MW)", "电站 C\n(25 MW)"]
    xs = np.arange(3)
    v3p = [eda["q1_photovoltaic_physics"][s]["models"]["3p"]["nMAE_pct"] for s in ("A", "B", "C")]
    vhgb = [eda["q1_photovoltaic_physics"][s]["nonparametric_hgb_5fold_nMAE_pct"] for s in ("A", "B", "C")]
    w = 0.34
    ax1.bar(xs - w / 2, v3p, w, color=GREEN, label="三参数物理模型")
    ax1.bar(xs + w / 2, vhgb, w, color=GRAY_BAR, label="梯度提升树 (5 折)")
    for i, (a, b) in enumerate(zip(v3p, vhgb)):
        ax1.text(i - w / 2, a + 0.012, f"{a:.3f}", ha="center", va="bottom", fontsize=7.5, color=GREEN, fontweight="bold")
        ax1.text(i + w / 2, b + 0.012, f"{b:.3f}", ha="center", va="bottom", fontsize=7.2, color=MUTED)
    ax1.set_xticks(xs, sites, fontsize=8.3)
    ax1.set_ylabel("归一化误差 (%)", fontsize=8.6)
    ax1.set_ylim(0, 0.56)
    ax1.grid(axis="y", color=GRID, lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=7.3, ncol=2, columnspacing=0.6, handlelength=1.0)
    ax1.set_title("a  物理转换模型优于非参数树模型", fontsize=9.8, color=NAVY, fontweight="bold", loc="left", pad=6)

    # (b) Autocorrelation comparison
    ax2 = fig.add_axes([0.56, 0.56, 0.41, 0.34])
    ac = eda["q5_cross_day_memory"]["daily_autocorr_lag1_7"]
    e_key = [k for k in ac.keys() if "e_k" in k][0]
    lags = np.array([1, 2, 3, 4])
    vk = [ac["k_day_lmd"]["pooled"][f"lag{l}"] for l in lags]
    ve = [ac[e_key]["pooled"][f"lag{l}"] for l in lags]
    ax2.bar(lags - 0.18, vk, 0.34, color=BLUE, label="日均归一化光照")
    ax2.bar(lags + 0.18, ve, 0.34, color=RED, label="天气预报误差")
    ax2.axhline(0, color=MUTED, lw=0.8)
    for l, a, b in zip(lags, vk, ve):
        ax2.text(l - 0.18, a + 0.02, f"{a:.2f}", ha="center", va="bottom", fontsize=7.3, color=BLUE, fontweight="bold")
        ax2.text(l + 0.18, b + (0.02 if b >= 0 else -0.02), f"{b:.2f}", ha="center",
                 va="bottom" if b >= 0 else "top", fontsize=7.3, color=RED)
    ax2.set_xticks(lags, [f"滞后 {l} 天" for l in lags], fontsize=8.1)
    ax2.set_ylabel("自相关系数", fontsize=8.6)
    ax2.set_ylim(-0.12, 0.78)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", fontsize=7.5)
    ax2.set_title("b  天气状态强持续，预报误差几乎无记忆", fontsize=9.8, color=NAVY, fontweight="bold", loc="left", pad=6)

    # (c) Smoothing blend comparison
    ax3 = fig.add_axes([0.09, 0.10, 0.88, 0.28])
    wi = eda["q3_within_day_and_wiener"]
    ow = wi["wiener_exact_unit_oracle"]
    pw = wi["pooled_wiener_summary"]
    names = ["电站 A", "电站 B", "电站 C", "三站均值"]
    sm_vals = [ow[s]["Oracle_Smooth_nMAE_pct"] for s in ("A", "B", "C")] + [pw["Oracle_Smooth_nMAE_pct"]]
    sc_vals = [ow[s]["Oracle_Scale_nMAE_pct"] for s in ("A", "B", "C")] + [pw["Oracle_Scale_nMAE_pct"]]
    wn_vals = [ow[s]["global_opt_nMAE_pct"] for s in ("A", "B", "C")] + [pw["global_opt_nMAE_pct"]]
    xx = np.arange(4)
    bw = 0.24
    ax3.bar(xx - bw, sm_vals, bw, color=GRAY_BAR, label="纯平滑曲线")
    ax3.bar(xx, sc_vals, bw, color=BLUE, label="纯比例缩放曲线")
    ax3.bar(xx + bw, wn_vals, bw, color=GREEN, label="最优加权混合（去噪 + 留细节）")
    for i, (sm, sc, wn) in enumerate(zip(sm_vals, sc_vals, wn_vals)):
        ax3.text(i - bw, sm + 0.025, f"{sm:.3f}", ha="center", va="bottom", fontsize=7.2, color=MUTED)
        ax3.text(i, sc + 0.025, f"{sc:.3f}", ha="center", va="bottom", fontsize=7.2, color=BLUE)
        ax3.text(i + bw, wn + 0.025, f"{wn:.3f}", ha="center", va="bottom", fontsize=7.4, color=GREEN, fontweight="bold")
    ax3.set_xticks(xx, names, fontsize=8.8)
    ax3.set_ylabel("理想日均下误差 (%)", fontsize=8.5)
    ax3.set_ylim(1.30, 2.22)
    ax3.grid(axis="y", color=GRID, lw=0.6)
    ax3.set_axisbelow(True)
    ax3.legend(loc="upper right", ncol=3, fontsize=7.5, columnspacing=1.0)
    ax3.set_title("c  日内曲线加权平滑可进一步降低波动误差（三站均值再降 0.043 个百分点）",
                  fontsize=9.6, color=NAVY, fontweight="bold", loc="left", pad=6)
    save_exact(fig, "fig_u_q3_eda.png")


# 3. fig_u_q3_model.png (5.45 x 3.86 in)
def make_q3_model() -> None:
    fig = plt.figure(figsize=(5.45, 3.86), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def sec_box(x, y, w, h, label, color=NAVY):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0",
                                    facecolor="#FAFCFE", edgecolor="#CBD5E1", lw=0.75, ls="--"))
        ax.text(x + 1.4, y + h - 2.3, label, ha="left", va="center",
                fontsize=6.8, fontweight="bold", color=color,
                bbox=dict(boxstyle="square,pad=0.18", fc="white", ec="none"))

    def arrow(x1, y1, x2, y2, color="#475569", lw=0.9, rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle="-|>,head_length=3.5,head_width=2.1",
                                     connectionstyle=f"arc3,rad={rad}",
                                     color=color, lw=lw, mutation_scale=1.0))

    ax.text(2.5, 96.3, "第三题核心方案：三态隐马尔可夫生成模型（纯概率 + 物理）",
            ha="left", va="center", fontsize=8.3, fontweight="bold", color=NAVY)
    ax.plot([2.5, 97.5], [93.2, 93.2], color=NAVY, lw=1.0)

    # Layer ①
    sec_box(2.5, 68.0, 95.0, 22.8, "① 因果输入与去周期特征提取（严格屏蔽预测日真实值）", NAVY)
    ax.add_patch(FancyBboxPatch((4.8, 70.6), 38.0, 15.6, boxstyle="square,pad=0",
                                facecolor="white", edgecolor="#94A3B8", lw=0.8))
    hx = np.linspace(0, 1, 56)
    hy = np.clip(np.sin(np.pi * (hx * 7 % 1)) ** 1.4 * np.repeat([0.9, 0.85, 0.5, 0.3, 0.4, 0.7, 0.8], 8), 0, 1)
    ax.plot(6.2 + hx * 26.0, 73.2 + hy * 8.4, color=NAVY, lw=0.95)
    fx = np.linspace(0, 1, 14)
    ax.plot(32.5 + fx * 8.8, 73.2 + np.sin(np.pi * fx) ** 1.3 * 0.72 * 8.4, color=AMBER, lw=1.1, ls="--")
    ax.plot([32.3, 32.3], [72.4, 83.2], color=RED, lw=0.75, ls=":")
    ax.text(19.2, 84.3, "过去 7 天历史观测", ha="center", va="center", fontsize=5.8, color=NAVY, fontweight="bold")
    ax.text(36.9, 84.3, "次日预报", ha="center", va="center", fontsize=5.7, color=AMBER, fontweight="bold")
    ax.text(36.9, 71.8, "实测已屏蔽", ha="center", va="center", fontsize=5.0, color=RED)
    ax.text(19.2, 71.8, "第 d−7 至 d−1 天", ha="center", va="center", fontsize=5.0, color=MUTED)

    arrow(43.4, 78.4, 48.2, 78.4, NAVY, 0.95)
    ax.add_patch(FancyBboxPatch((48.8, 70.6), 46.2, 15.6, boxstyle="square,pad=0",
                                facecolor="white", edgecolor=BLUE, lw=0.9))
    ax.text(71.9, 83.5, "物理先验与日级特征构建", ha="center", va="center", fontsize=6.6, fontweight="bold", color=BLUE)
    ax.text(51.2, 79.2, "• 三参数光照-温度物理映射（保持单调性）", ha="left", va="center", fontsize=5.5, color=SLATE)
    ax.text(51.2, 75.8, "• 除以理论晴空上限，剔除季节与昼夜周期", ha="left", va="center", fontsize=5.5, color=SLATE)
    ax.text(51.2, 72.4, "• 提取 4 维日特征：实测/预报的均值与波动", ha="left", va="center", fontsize=5.5, color=NAVY, fontweight="bold")

    arrow(50.0, 67.8, 50.0, 64.0, NAVY, 1.0)

    # Layer ②
    sec_box(2.5, 31.2, 95.0, 32.5, "② 特征标准化 + 三态隐马尔可夫模型（HMM）前向推断", BLUE)
    ax.add_patch(FancyBboxPatch((4.8, 33.8), 49.0, 25.0, boxstyle="square,pad=0",
                                facecolor="white", edgecolor="#94A3B8", lw=0.8))
    ax.text(29.3, 56.6, "三站共享状态转移矩阵（EM 算法无监督学习）", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=NAVY)
    states = [
        (13.2, 43.2, "阴天", "均值 0.30", "#64748B", "#F1F5F9", "0.756"),
        (29.3, 43.2, "多云", "均值 0.64", BLUE, BLUE_PALE, "0.646"),
        (45.4, 43.2, "晴天", "均值 0.91", GREEN, GREEN_PALE, "0.779"),
    ]
    for sx, sy, sname, smu, ec, fc, stay in states:
        ax.add_patch(Ellipse((sx, sy), 8.6, 11.8, facecolor=fc, edgecolor=ec, lw=1.15))
        ax.text(sx, sy + 1.3, sname, ha="center", va="center", fontsize=5.9, fontweight="bold", color=NAVY)
        ax.text(sx, sy - 1.9, smu, ha="center", va="center", fontsize=4.8, color=SLATE)
        ax.add_patch(FancyArrowPatch((sx - 1.9, sy + 5.5), (sx + 1.9, sy + 5.5),
                                     arrowstyle="-|>,head_length=2.8,head_width=1.8",
                                     connectionstyle="arc3,rad=-0.85", color=ec, lw=0.85))
        ax.text(sx, sy + 9.2, stay, ha="center", va="center", fontsize=5.0, fontweight="bold", color=ec)
    arrow(17.7, 44.6, 24.8, 44.6, "#475569", 0.85, rad=-0.22)
    ax.text(21.25, 47.4, "0.20", ha="center", va="center", fontsize=4.7, color="#475569")
    arrow(24.8, 42.2, 17.7, 42.2, "#475569", 0.85, rad=-0.22)
    ax.text(21.25, 39.4, "0.19", ha="center", va="center", fontsize=4.7, color="#475569")
    arrow(33.8, 44.6, 40.9, 44.6, "#475569", 0.85, rad=-0.22)
    ax.text(37.35, 47.4, "0.16", ha="center", va="center", fontsize=4.7, color="#475569")
    arrow(40.9, 42.2, 33.8, 42.2, "#475569", 0.85, rad=-0.22)
    ax.text(37.35, 39.4, "0.17", ha="center", va="center", fontsize=4.7, color="#475569")
    ax.text(29.3, 35.6, "先做折内标准化再正则化 → 防止协方差病态", ha="center", va="center", fontsize=5.2, color=MUTED)

    arrow(54.3, 46.3, 58.6, 46.3, BLUE, 0.95)
    ax.add_patch(FancyBboxPatch((59.2, 33.8), 35.8, 25.0, boxstyle="square,pad=0",
                                facecolor="white", edgecolor="#94A3B8", lw=0.8))
    ax.text(77.1, 56.6, "前向滤波 + 预报似然 → 后验中位数", ha="center", va="center",
            fontsize=5.7, fontweight="bold", color=NAVY)
    kx = np.linspace(0.05, 1.05, 140)
    g0 = 0.25 * np.exp(-0.5 * ((kx - 0.30) / 0.08) ** 2)
    g1 = 0.48 * np.exp(-0.5 * ((kx - 0.63) / 0.09) ** 2)
    g2 = 0.30 * np.exp(-0.5 * ((kx - 0.91) / 0.06) ** 2)
    gsum = g0 + g1 + g2
    px = 62.0 + (kx - 0.05) * 30.0
    ax.fill_between(px, 39.5, 39.5 + gsum * 21.0, color=BLUE_PALE, alpha=0.85)
    ax.plot(px, 39.5 + g0 * 21.0, color="#64748B", lw=0.7, ls=":")
    ax.plot(px, 39.5 + g1 * 21.0, color=BLUE, lw=0.7, ls=":")
    ax.plot(px, 39.5 + g2 * 21.0, color=GREEN, lw=0.7, ls=":")
    ax.plot(px, 39.5 + gsum * 21.0, color=NAVY, lw=1.2)
    ax.plot([62.0, 92.5], [39.5, 39.5], color="#64748B", lw=0.75)
    med_x = 62.0 + (0.66 - 0.05) * 30.0
    ax.plot([med_x, med_x], [39.5, 52.8], color=RED, lw=1.15, ls="--")
    ax.text(med_x + 0.8, 52.0, "中位数", ha="left", va="center", fontsize=5.2, color=RED, fontweight="bold")
    ax.text(77.1, 37.6, "针对 MAE 指标取混合分布中位数", ha="center", va="center", fontsize=5.0, color=SLATE)
    ax.text(77.1, 35.4, "仅用 7 步因果前向递推，零未来泄漏", ha="center", va="center", fontsize=5.0, color=GREEN, fontweight="bold")

    arrow(50.0, 31.0, 50.0, 27.0, GREEN, 1.0)

    # Layer ③
    sec_box(2.5, 4.0, 95.0, 22.8, "③ 单参数加权平滑与物理约束输出（无需复杂黑箱模型）", GREEN)
    ax.add_patch(FancyBboxPatch((4.8, 6.6), 34.0, 15.2, boxstyle="square,pad=0",
                                facecolor="white", edgecolor="#94A3B8", lw=0.8))
    tx = np.linspace(0, 1, 60)
    gs = np.sin(np.pi * tx) ** 1.25 * 0.72
    gl = gs * (1 + 0.22 * np.sin(9 * tx))
    gb = 0.85 * gl + 0.15 * gs
    ax.plot(6.5 + tx * 30.5, 9.0 + gs * 9.0, color="#94A3B8", lw=0.85, ls="--")
    ax.plot(6.5 + tx * 30.5, 9.0 + gl * 9.0, color=BLUE, lw=0.85, alpha=0.85)
    ax.plot(6.5 + tx * 30.5, 9.0 + gb * 9.0, color=GREEN, lw=1.35)
    ax.text(21.8, 20.1, "α · 比例缩放  +  (1−α) · 平滑曲线", ha="center", va="center",
            fontsize=5.6, fontweight="bold", color=NAVY)
    ax.text(21.8, 7.6, "蓝:保留细节  灰虚:平滑  绿:混合输出", ha="center", va="center", fontsize=4.8, color=MUTED)

    arrow(39.4, 14.2, 43.8, 14.2, GREEN, 0.95)
    ax.add_patch(FancyBboxPatch((44.4, 6.6), 24.5, 15.2, boxstyle="square,pad=0",
                                facecolor="white", edgecolor=GREEN, lw=0.9))
    ax.text(56.65, 17.8, "物理公式转换", ha="center", va="center", fontsize=6.3, fontweight="bold", color=GREEN)
    ax.text(56.65, 13.4, "结合预报温度映射为功率", ha="center", va="center", fontsize=5.2, color=SLATE)
    ax.text(56.65, 9.6, "仅使用已知天气预报", ha="center", va="center", fontsize=4.9, color=MUTED)

    arrow(69.5, 14.2, 73.9, 14.2, GREEN, 0.95)
    ax.add_patch(FancyBboxPatch((74.5, 6.6), 20.5, 15.2, boxstyle="square,pad=0",
                                facecolor=GREEN_PALE, edgecolor=GREEN, lw=1.0))
    ax.text(84.75, 17.8, "输出 96 点", ha="center", va="center", fontsize=6.4, fontweight="bold", color=GREEN)
    ax.text(84.75, 13.4, "限制在 [0, 装机容量]", ha="center", va="center", fontsize=5.1, color=NAVY)
    ax.text(84.75, 9.6, "夜间强制输出 0", ha="center", va="center", fontsize=5.2, color=GREEN, fontweight="bold")

    save_exact(fig, "fig_u_q3_model.png")


# 4. fig_u_q3_ablation_forest.png (7.10 x 2.34 in)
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

    fig = plt.figure(figsize=(7.10, 2.34), facecolor="white")
    ax = fig.add_axes([0.31, 0.23, 0.66, 0.65])
    ax.axvline(0.0, color=MUTED, ls="--", lw=1.1, zorder=1)
    for i, (key, label) in enumerate(selected):
        r = raw[key]
        d, lo, hi, span0 = r["table_a_diff_pp"], r["pct_ci95_lo_pp"], r["pct_ci95_hi_pp"], r["spans_zero_pct"]
        col = "#94A3B8" if span0 else (GREEN if r["lhs"] == "A2" else BLUE)
        ax.plot([lo, hi], [i, i], color=col, lw=2.6, solid_capstyle="round", zorder=2)
        ax.scatter([d], [i], color=col, s=46, zorder=3, edgecolors="white", lw=0.8)
        tag = f"{d:+.4f}" + (" (跨 0，无定论)" if span0 else f" ({r['fold_wins_of_7']}/7 折胜)")
        if span0 or key == "A5 - Diag_T_pool":
            ax.text(hi + 0.004, i, tag, va="center", ha="left", fontsize=7.6, color="#64748B" if span0 else col,
                    fontweight="normal" if span0 else "bold")
        else:
            ax.text(lo - 0.004, i, tag, va="center", ha="right", fontsize=7.6, color=col, fontweight="bold")

    ax.set_yticks(range(len(selected)), [x[1] for x in selected], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(-0.165, 0.072)
    ax.set_xlabel("主验证误差差值（百分点；负值表示左侧模型更好）", fontsize=8.3)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("关键消融对比：95% 置信区间（按 7 天时间块自助抽样 2,000 次）",
                 fontsize=9.3, color=NAVY, fontweight="bold", loc="left", pad=5)
    save_exact(fig, "fig_u_q3_ablation_forest.png")


# 5. fig_u_q3_counter_ceiling.png (5.39 x 2.76 in)
def make_q3_counter_ceiling() -> None:
    eda_v2 = json.loads((Q3 / "eda_v2_residual_summary.json").read_text(encoding="utf-8"))
    kd = eda_v2["2_daily_kday_models"]["A"]
    ou = eda_v2["3_three_block_ou_kf"]["A"]
    oc = eda_v2["1_oracle_ceiling_decomposition"]["A"]

    fig = plt.figure(figsize=(5.39, 2.76), facecolor="white")
    ax1 = fig.add_axes([0.25, 0.16, 0.28, 0.71])
    models = [
        ("4 态 HMM", kd["HMM_D4_K4"]["delta_vs_A2_pp"], AMBER),
        ("5 态 HMM", kd["HMM_D4_K5"]["delta_vs_A2_pp"], AMBER),
        ("平滑样条", kd["L1_Calib_nodoy"]["delta_vs_A2_pp"], RED),
        ("线性卡尔曼", kd["KF_OU_lin"]["delta_vs_A2_pp"], RED),
        ("对数卡尔曼", kd["KF_OU_logit"]["delta_vs_A2_pp"], RED),
        ("分时段卡尔曼", ou["OU3_blk_minus_A2_pp"], RED),
        ("仅用原始预报", kd["k_day_nwp"]["delta_vs_A2_pp"], GRAY_BAR),
    ]
    ys = np.arange(len(models))
    vals = [m[1] for m in models]
    ax1.barh(ys, vals, height=0.62, color=[m[2] for m in models])
    for y, v in zip(ys, vals):
        ax1.text(v + 0.008, y, f"+{v:.3f}", va="center", ha="left", fontsize=6.6, color=SLATE, fontweight="bold")
    ax1.set_yticks(ys, [m[0] for m in models], fontsize=7.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 0.43)
    ax1.set_xlabel("比本文模型多错 (百分点)", fontsize=7.5)
    ax1.grid(axis="x", color=GRID, lw=0.6)
    ax1.set_title("a  其他经典方法落后幅度", fontsize=8.6, color=NAVY, fontweight="bold", loc="left", pad=5)

    ax2 = fig.add_axes([0.64, 0.16, 0.33, 0.71])
    layers = [
        ("本文\n模型", oc["A2"], BLUE),
        ("已知\n真温度", oc["TempOracle"], "#5A8BB8"),
        ("已知\n日均光", oc["KdayOracle_aGlob"], AMBER),
        ("已知分\n时段光", oc["Block3Oracle"], "#C98A3A"),
        ("物理\n下限", oc["PhysFloor"], GREEN),
    ]
    xs = np.arange(len(layers))
    lvals = [x[1] for x in layers]
    ax2.bar(xs, lvals, width=0.58, color=[x[2] for x in layers])
    for x, v in zip(xs, lvals):
        ax2.text(x, v + 0.06, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, color=NAVY, fontweight="bold")
    ax2.set_xticks(xs, [x[0] for x in layers], fontsize=6.8)
    ax2.set_ylim(0, 3.25)
    ax2.set_ylabel("归一化误差 (%)", fontsize=7.6)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.set_title("b  误差来源理论上限", fontsize=8.6, color=NAVY, fontweight="bold", loc="left", pad=5)
    save_exact(fig, "fig_u_q3_counter_ceiling.png")


# 6. fig_u_q3_alpha_drift.png (3.32 x 2.22 in)
def make_q3_alpha_drift() -> None:
    summary = json.loads((Q3 / "summary_agy.json").read_text(encoding="utf-8"))
    s2_res = json.loads((Q3 / "stage2_result_agy.json").read_text(encoding="utf-8"))
    hm = json.loads((Q3 / "hmm_matrix_agy.json").read_text(encoding="utf-8"))

    labels = ["折1", "折2", "折3", "折4", "折5", "折6", "折7", "11月", "全年"]
    vals = [summary["per_fold_params"][f"F{i}"]["alpha_global"] for i in range(1, 8)] + [
        s2_res["single_run_fit_info"]["alpha_global"],
        hm["alpha_global_365d"],
    ]
    xs = np.arange(len(labels))

    fig = plt.figure(figsize=(3.32, 2.22), facecolor="white")
    ax = fig.add_axes([0.17, 0.21, 0.79, 0.66])
    ax.plot(xs[:7], vals[:7], color=BLUE, marker="o", lw=1.9, markersize=4.5, label="滚动验证折")
    ax.plot(xs[6:], vals[6:], color=RED, marker="s", lw=1.9, ls="--", markersize=4.8, label="年末扩展")
    for xi, v in zip(xs, vals):
        dy = 0.025 if xi not in (5,) else -0.055
        va = "bottom" if dy > 0 else "top"
        ax.text(xi, v + dy, f"{v:.2f}", ha="center", va=va, fontsize=6.4,
                color=RED if xi >= 7 else NAVY, fontweight="bold")
    ax.axhline(0.50, color=MUTED, ls=":", lw=0.9)
    ax.set_xticks(xs, labels, fontsize=6.9)
    ax.set_ylabel("平滑权重 α", fontsize=7.9)
    ax.set_ylim(0.45, 1.05)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.14), fontsize=6.6)
    ax.set_title("平滑权重随季节变化：夏降冬升", fontsize=8.4, color=NAVY, fontweight="bold", loc="left", pad=5)
    save_exact(fig, "fig_u_q3_alpha_drift.png")


if __name__ == "__main__":
    make_q1_workflow()
    make_q3_eda()
    make_q3_model()
    make_q3_forest()
    make_q3_counter_ceiling()
    make_q3_alpha_drift()
    print("OK: generated 6 universal-term 300 DPI charts")
