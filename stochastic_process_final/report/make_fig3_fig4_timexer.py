"""生成报告第四章（TimeXer-HMM 跨模态联合预测）最新图 3 与图 4。

严格读取 q3_agy/summary_q3_joint.json、q3_agy/stage2_joint_result.json 与 q3_agy/summary_agy.json。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
Q3 = ROOT / "q3_agy"
FIG = ROOT / "figures"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

NAVY = "#1B365D"
BLUE = "#2B6CB0"
TEAL = "#2F855A"
AMBER = "#C05621"
GRAY = "#718096"
LIGHT = "#E2E8F0"
RED = "#C53030"


def _clean(ax, axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#A0AEC0")
    ax.spines["bottom"].set_color("#A0AEC0")
    ax.grid(axis=axis, color=LIGHT, lw=0.7, ls="-", alpha=0.8)
    ax.set_axisbelow(True)


def make_fig3() -> None:
    js = json.loads((Q3 / "summary_q3_joint.json").read_text(encoding="utf-8"))
    old = json.loads((Q3 / "summary_agy.json").read_text(encoding="utf-8"))
    t175 = js["table_175d"]
    pw = js["pairwise_bootstrap"]

    fig = plt.figure(figsize=(10.5, 4.1), dpi=240, facecolor="white")

    # (a) 175 天主验证误差阶梯
    ax1 = fig.add_axes([0.14, 0.16, 0.34, 0.72])
    _clean(ax1, "x")
    items = [
        ("官方岭回归", old["table_a_summary"]["B1_Ridge"]["nMAE_pct"], GRAY),
        ("仅预报树", old["table_a_summary"]["B3_F_Only"]["nMAE_pct"], "#90CDF4"),
        ("历史+预报树", old["table_a_summary"]["Diag_T_pool"]["nMAE_pct"], "#63B3ED"),
        ("原始功率HMM", t175["Abl_RawPowerHMM"]["nMAE_pct"], RED),
        ("两阶段HMM", t175["M1_TwoStage_CondHMM"]["nMAE_pct"], AMBER),
        ("无门控拼接", t175["Abl_ConcatNoGate"]["nMAE_pct"], "#DD6B20"),
        ("TimeXer-HMM", t175["Proposed_TimeXerHMM"]["nMAE_pct"], TEAL),
    ]
    ys = np.arange(len(items))
    vals = [x[1] for x in items]
    ax1.barh(ys, vals, height=0.62, color=[x[2] for x in items])
    for y, v in zip(ys, vals):
        ax1.text(v + 0.025, y, f"{v:.4f}%", va="center", ha="left", fontsize=7.6,
                 color=TEAL if y == len(items) - 1 else "#1A202C",
                 fontweight="bold" if y >= len(items) - 3 else "normal")
    ax1.set_yticks(ys, [x[0] for x in items], fontsize=8.0, color="#1A202C")
    ax1.invert_yaxis()
    ax1.set_xlim(2.50, 3.48)
    ax1.set_xlabel("175 天主验证 nMAE (%)", fontsize=8.5, fontweight="bold", color=NAVY)
    ax1.set_title("(a) 1–11 月滚动主验证阶梯", fontsize=9.8, fontweight="bold", color=NAVY, loc="left", pad=6)

    # (b) 7 日块自助法 95% 置信区间森林图
    ax2 = fig.add_axes([0.66, 0.16, 0.31, 0.72])
    _clean(ax2, "x")
    ax2.axvline(0.0, color="#4A5568", ls="--", lw=1.1, zorder=1)
    specs = [
        ("Proposed_TimeXerHMM - M1_TwoStage_CondHMM", "联合 vs 两阶段"),
        ("Proposed_TimeXerHMM - Abl_ConcatNoGate", "门控 vs 无门控"),
        ("Abl_ConcatNoGate - M1_TwoStage_CondHMM", "无门控 vs 两阶段"),
        ("Proposed_TimeXerHMM - Abl_RawPowerHMM", "气象令牌 vs 功率HMM"),
        ("Proposed_TimeXerHMM - Abl_TempHistDrift", "季节不变 vs 含温滞后"),
    ]
    for i, (k, lbl) in enumerate(specs):
        r = pw[k]
        d, lo, hi, sz = r["mean_diff_pp"], r["ci95_lo_pp"], r["ci95_hi_pp"], r["spans_zero"]
        c = GRAY if sz else TEAL
        ax2.plot([lo, hi], [i, i], color=c, lw=2.5, solid_capstyle="round", zorder=2)
        ax2.scatter([d], [i], color=c, s=42, zorder=3, edgecolors="white", lw=0.8)
        ax2.text(hi + 0.002, i, f"{d:+.4f}" + (" (跨0)" if sz else "*"),
                 va="center", ha="left", fontsize=7.4, color=c, fontweight="bold" if not sz else "normal")
    ax2.set_yticks(range(len(specs)), [x[1] for x in specs], fontsize=7.8, color="#1A202C")
    ax2.invert_yaxis()
    ax2.set_xlim(-0.072, 0.035)
    ax2.set_xlabel("配对差值 (pp，负值更优)", fontsize=8.5, fontweight="bold", color=NAVY)
    ax2.set_title("(b) 95% 块自助法置信区间 (*不跨0)", fontsize=9.8, fontweight="bold", color=NAVY, loc="left", pad=6)

    fig.savefig(FIG / "fig3_q3_ablation_ladder.png", dpi=240, facecolor="white")
    fig.savefig(FIG / "fig3_q3_ablation_ladder.pdf", facecolor="white")
    plt.close(fig)


def make_fig4() -> None:
    js = json.loads((Q3 / "summary_q3_joint.json").read_text(encoding="utf-8"))
    s2 = json.loads((Q3 / "stage2_joint_result.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(10.5, 5.4), dpi=240, facecolor="white")

    # (a) 全年 365 天转移矩阵 A
    ax1 = fig.add_axes([0.09, 0.57, 0.34, 0.35])
    A = np.array(s2["full_365_A"], float)
    mu0 = s2["full_365_mu0_orig"]
    ax1.imshow(A, cmap="Blues", vmin=0.0, vmax=0.86, aspect="auto")
    ax1.set_xticks([0, 1, 2], ["阴天", "多云", "晴朗"], fontsize=8.0)
    ax1.set_yticks([0, 1, 2], [f"阴天({mu0[0]:.2f})", f"多云({mu0[1]:.2f})", f"晴朗({mu0[2]:.2f})"], fontsize=7.8)
    for r in range(3):
        for c in range(3):
            v = A[r, c]
            ax1.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=8.6,
                     color="white" if v > 0.45 else "#1A202C", fontweight="bold" if r == c else "normal")
    ax1.tick_params(length=0)
    ax1.set_title("(a) 全年 365 天共享转移矩阵 A", fontsize=9.5, fontweight="bold", color=NAVY, loc="left", pad=6)

    # (b) 7 折逐折误差对比
    ax2 = fig.add_axes([0.55, 0.57, 0.41, 0.35])
    _clean(ax2, "y")
    pf_ts = js["per_fold_nmae_pct"]["M1_TwoStage_CondHMM"]
    pf_pr = js["per_fold_nmae_pct"]["Proposed_TimeXerHMM"]
    xs = np.arange(7)
    ax2.plot(xs, pf_ts, color=GRAY, marker="s", lw=1.6, ls="--", ms=4.5, label="两阶段条件 HMM")
    ax2.plot(xs, pf_pr, color=TEAL, marker="o", lw=2.1, ms=5.0, label="TimeXer-HMM 联合 (6/7胜)")
    for xi, (a, b) in enumerate(zip(pf_ts, pf_pr)):
        d = b - a
        ax2.text(xi, b + (-0.18 if d < 0 else 0.14), f"{d:+.3f}",
                 ha="center", va="top" if d < 0 else "bottom", fontsize=6.6,
                 color=TEAL if d < 0 else RED, fontweight="bold")
    ax2.set_xticks(xs, [f"F{i}" for i in range(1, 8)], fontsize=8.0)
    ax2.set_ylim(1.60, 4.02)
    ax2.set_ylabel("折验证 nMAE (%)", fontsize=8.2, fontweight="bold", color=NAVY)
    ax2.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", edgecolor=LIGHT)
    ax2.set_title("(b) 7 折逐折误差对比（标注联合相对差值 pp）", fontsize=9.5, fontweight="bold", color=NAVY, loc="left", pad=6)

    # (c) 分天气状态增益
    ax3 = fig.add_axes([0.09, 0.11, 0.36, 0.32])
    _clean(ax3, "y")
    sb = js["state_breakdown_175d"]
    skeys = ["overcast", "cloudy", "sunny"]
    diffs = [sb[k]["diff_pp"] for k in skeys]
    ax3.bar(np.arange(3), diffs, width=0.52, color=[GRAY, TEAL, GRAY])
    ax3.axhline(0.0, color="#4A5568", lw=0.9)
    for i, v in enumerate(diffs):
        ax3.text(i, v - 0.0022, f"{v:+.4f} pp", ha="center", va="top", fontsize=7.8,
                 color=TEAL if i == 1 else "#4A5568", fontweight="bold")
    ax3.set_xticks(np.arange(3), ["阴天(201站日)", "多云(171站日)", "晴朗(153站日)"], fontsize=7.8)
    ax3.set_ylim(-0.056, 0.006)
    ax3.set_ylabel("相对两阶段差值 (pp)", fontsize=8.0, fontweight="bold", color=NAVY)
    ax3.set_title("(c) 分天气状态增益（多云态主导）", fontsize=9.5, fontweight="bold", color=NAVY, loc="left", pad=6)

    # (d) 正午 12–14 时低估偏置 + 12 月本地自测
    ax4 = fig.add_axes([0.55, 0.11, 0.41, 0.32])
    _clean(ax4, "y")
    lbls = ["12月\nA站", "12月\nB站", "12月\nC站", "12月\n均值"]
    dec = s2["dec_by_site"]
    nv = [dec[s]["naive_nMAE_pct"] for s in ("A", "B", "C")] + [s2["dec_overall_naive_pct"]]
    sv = [dec[s]["solution_nMAE_pct"] for s in ("A", "B", "C")] + [s2["dec_overall_solution_pct"]]
    bx = np.arange(4)
    ax4.bar(bx - 0.17, nv, 0.32, color=LIGHT, edgecolor=GRAY, lw=0.6, label="昨日重放基准")
    ax4.bar(bx + 0.17, sv, 0.32, color=BLUE, label="TimeXer-HMM")
    for i, (a, b) in enumerate(zip(nv, sv)):
        ax4.text(i - 0.17, a + 0.07, f"{a:.2f}%", ha="center", va="bottom", fontsize=6.8, color="#4A5568")
        ax4.text(i + 0.17, b + 0.07, f"{b:.2f}%", ha="center", va="bottom", fontsize=7.0, color=NAVY, fontweight="bold")
    ax4.set_xticks(bx, lbls, fontsize=8.0)
    ax4.set_ylim(0, 4.15)
    ax4.set_ylabel("12 月自测 nMAE (%)", fontsize=8.0, fontweight="bold", color=NAVY)
    ax4.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", edgecolor=LIGHT)
    ax4.set_title("(d) 原版 run.py 12 月本地自测（12 例非盲测）", fontsize=9.5, fontweight="bold", color=NAVY, loc="left", pad=6)

    fig.savefig(FIG / "fig4_q3_diagnostics_and_case.png", dpi=240, facecolor="white")
    fig.savefig(FIG / "fig4_q3_diagnostics_and_case.pdf", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_fig3()
    make_fig4()
    print("OK: 已生成报告最新图 3 与图 4 (PNG/PDF)")
