"""生成报告第四章（Spectral-Bayes HMM + Masked-OU Wiener）最新图 3 与图 4。

自动兼容发布目录（q3_hmm）与工作目录（q3_agy），严格由实验 JSON 驱动。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "q3_hmm").exists():
    Q3 = ROOT / "q3_hmm"
    OLD_SUMMARY = "summary.json"
else:
    Q3 = ROOT / "q3_agy"
    OLD_SUMMARY = "summary_agy.json"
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
    sb = json.loads((Q3 / "summary_q3_spectral_bayes.json").read_text(encoding="utf-8"))
    old = json.loads((Q3 / OLD_SUMMARY).read_text(encoding="utf-8"))
    t175 = sb["table_175d"]
    pw = sb["pairwise_bootstrap"]

    fig = plt.figure(figsize=(10.5, 4.15), dpi=240, facecolor="white")

    # (a) 175 天主验证误差阶梯
    ax1 = fig.add_axes([0.16, 0.16, 0.31, 0.72])
    _clean(ax1, "x")
    items = [
        ("官方岭回归", old["table_a_summary"]["B1_Ridge"]["nMAE_pct"], GRAY),
        ("仅预报树", old["table_a_summary"]["B3_F_Only"]["nMAE_pct"], "#90CDF4"),
        ("历史+预报树", old["table_a_summary"]["Diag_T_pool"]["nMAE_pct"], "#63B3ED"),
        ("两阶段HMM", t175["M1_TwoStage_CondHMM"]["nMAE_pct"], "#A0AEC0"),
        ("TimeXer-HMM v1", t175["TimeXer_HMM_v1"]["nMAE_pct"], AMBER),
        ("去频谱/线性消融", t175["Abl_LinearNoFFT"]["nMAE_pct"], "#DD6B20"),
        ("Spectral-Bayes", t175["Proposed_SpectralBayes"]["nMAE_pct"], TEAL),
    ]
    ys = np.arange(len(items))
    vals = [x[1] for x in items]
    ax1.barh(ys, vals, height=0.62, color=[x[2] for x in items])
    for y, v in zip(ys, vals):
        ax1.text(
            v + 0.025,
            y,
            f"{v:.4f}%",
            va="center",
            ha="left",
            fontsize=7.3,
            color=TEAL if y == len(items) - 1 else "#1A202C",
            fontweight="bold" if y == len(items) - 1 else "normal",
        )
    ax1.set_yticks(ys, [x[0] for x in items], fontsize=7.6, color="#1A202C")
    ax1.invert_yaxis()
    ax1.set_xlim(2.10, 3.58)
    ax1.set_xlabel("175 天主验证 nMAE (%)", fontsize=8.4, fontweight="bold", color=NAVY)
    ax1.set_title("(a) 1–11 月滚动主验证阶梯", fontsize=9.6, fontweight="bold", color=NAVY, loc="left", pad=6)

    # (b) 7 日块自助法 95% 置信区间森林图
    ax2 = fig.add_axes([0.67, 0.16, 0.30, 0.72])
    _clean(ax2, "x")
    ax2.axvline(0.0, color="#4A5568", ls="--", lw=1.1, zorder=1)
    specs = [
        ("Proposed_SpectralBayes - M1_TwoStage_CondHMM", "SB-HMM vs 两阶段"),
        ("Proposed_SpectralBayes - TimeXer_HMM_v1", "SB-HMM vs TimeXer"),
        ("Proposed_SpectralBayes - Abl_LinearNoFFT", "SB-HMM vs 去频谱"),
        ("Proposed_SpectralBayes - Abl_NoPwrGH", "SB-HMM vs 去GH"),
        ("Proposed_SpectralBayes - Abl_SharedTrans", "SB-HMM vs 共享转移"),
        ("Proposed_SpectralBayes - Abl_NoCoupling", "SB-HMM vs 去耦合"),
    ]
    for i, (k, _) in enumerate(specs):
        r = pw[k]
        d, lo, hi, sz = r["mean_diff_pp"], r["ci95_lo_pp"], r["ci95_hi_pp"], r["spans_zero"]
        c = GRAY if sz else TEAL
        ax2.plot([lo, hi], [i, i], color=c, lw=2.5, solid_capstyle="round", zorder=2)
        ax2.scatter([d], [i], color=c, s=40, zorder=3, edgecolors="white", lw=0.8)
        lbl_txt = f"{d:+.4f}" + (" (跨0)" if sz else "*")
        if not sz and hi > -0.10 and hi < 0.0:
            ax2.text(
                lo - 0.015,
                i,
                lbl_txt,
                va="center",
                ha="right",
                fontsize=7.2,
                color=c,
                fontweight="bold",
            )
        else:
            ax2.text(
                hi + 0.015,
                i,
                lbl_txt,
                va="center",
                ha="left",
                fontsize=7.2,
                color=c,
                fontweight="bold" if not sz else "normal",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85),
            )
    ax2.set_yticks(range(len(specs)), [x[1] for x in specs], fontsize=7.6, color="#1A202C")
    ax2.invert_yaxis()
    ax2.set_xlim(-0.56, 0.24)
    ax2.set_xlabel("配对差值 (pp，负值更优)", fontsize=8.4, fontweight="bold", color=NAVY)
    ax2.set_title("(b) 95% 块自助法置信区间 (*不跨0)", fontsize=9.6, fontweight="bold", color=NAVY, loc="left", pad=6)

    fig.savefig(FIG / "fig3_q3_ablation_ladder.png", dpi=240, facecolor="white")
    fig.savefig(FIG / "fig3_q3_ablation_ladder.pdf", facecolor="white")
    plt.close(fig)


def make_fig4() -> None:
    sb = json.loads((Q3 / "summary_q3_spectral_bayes.json").read_text(encoding="utf-8"))
    s2 = json.loads((Q3 / "stage2_spectral_bayes_result.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(10.5, 5.4), dpi=240, facecolor="white")

    # (a) 全年 365 天池化转移矩阵 T_pool
    ax1 = fig.add_axes([0.10, 0.57, 0.33, 0.35])
    T_pool = np.array(s2["full_365_T_pool"], float)
    kl_mu = sb["full_365d_hmm_audit"]["kl_means_by_state"]
    ax1.imshow(T_pool, cmap="Blues", vmin=0.0, vmax=0.86, aspect="auto")
    ax1.set_xticks([0, 1, 2], ["阴天", "多云", "晴朗"], fontsize=8.0)
    ax1.set_yticks(
        [0, 1, 2],
        [f"阴天({kl_mu[0]:.2f})", f"多云({kl_mu[1]:.2f})", f"晴朗({kl_mu[2]:.2f})"],
        fontsize=7.8,
    )
    for r in range(3):
        for c in range(3):
            v = T_pool[r, c]
            ax1.text(
                c,
                r,
                f"{v:.3f}",
                ha="center",
                va="center",
                fontsize=8.6,
                color="white" if v > 0.45 else "#1A202C",
                fontweight="bold" if r == c else "normal",
            )
    ax1.tick_params(length=0)
    ax1.set_title("(a) 全年 365 天池化转移矩阵 T_pool", fontsize=9.5, fontweight="bold", color=NAVY, loc="left", pad=6)

    # (b) 7 折逐折误差对比
    ax2 = fig.add_axes([0.55, 0.57, 0.41, 0.35])
    _clean(ax2, "y")
    pf_ts = sb["per_fold_nmae_pct"]["M1_TwoStage_CondHMM"]
    pf_tx = sb["per_fold_nmae_pct"]["TimeXer_HMM_v1"]
    pf_sb = sb["per_fold_nmae_pct"]["Proposed_SpectralBayes"]
    xs = np.arange(7)
    ax2.plot(xs, pf_ts, color=GRAY, marker="s", lw=1.4, ls="--", ms=4.0, label="两阶段 HMM")
    ax2.plot(xs, pf_tx, color=AMBER, marker="^", lw=1.6, ls="-.", ms=4.3, label="TimeXer-HMM v1")
    ax2.plot(xs, pf_sb, color=TEAL, marker="o", lw=2.1, ms=5.0, label="Spectral-Bayes (7/7胜)")
    for xi, (tx, sp) in enumerate(zip(pf_tx, pf_sb)):
        d = sp - tx
        dx, ha_lbl, dy = (0.0, "center", -0.14)
        if xi == 2:  # F3: avoid descending line toward F4
            dx, ha_lbl, dy = (-0.08, "right", -0.12)
        ax2.text(
            xi + dx,
            sp + dy,
            f"{d:+.3f}",
            ha=ha_lbl,
            va="top",
            fontsize=6.5,
            color=TEAL,
            fontweight="bold",
        )
    ax2.set_xticks(xs, [f"F{i}" for i in range(1, 8)], fontsize=8.0)
    ax2.set_ylim(1.25, 4.10)
    ax2.set_ylabel("折验证 nMAE (%)", fontsize=8.2, fontweight="bold", color=NAVY)
    ax2.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white", edgecolor=LIGHT)
    ax2.set_title("(b) 7 折逐折对比（标相对 TimeXer 差值 pp）", fontsize=9.5, fontweight="bold", color=NAVY, loc="left", pad=6)

    # (c) 分天气状态增益（较两阶段 HMM）
    ax3 = fig.add_axes([0.10, 0.11, 0.35, 0.32])
    _clean(ax3, "y")
    st_bk = sb["state_breakdown_175d"]
    skeys = ["overcast", "cloudy", "sunny"]
    diffs = [st_bk[k]["diff_vs_two_stage_pp"] for k in skeys]
    ax3.bar(np.arange(3), diffs, width=0.52, color=[BLUE, TEAL, TEAL])
    ax3.axhline(0.0, color="#4A5568", lw=0.9)
    for i, v in enumerate(diffs):
        ax3.text(i, v - 0.015, f"{v:+.4f} pp", ha="center", va="top", fontsize=7.6, color=NAVY, fontweight="bold")
    ax3.set_xticks(
        np.arange(3),
        [
            f"阴天({st_bk['overcast']['n_site_days']}站日)",
            f"多云({st_bk['cloudy']['n_site_days']}站日)",
            f"晴朗({st_bk['sunny']['n_site_days']}站日)",
        ],
        fontsize=7.6,
    )
    ax3.set_ylim(-0.56, 0.05)
    ax3.set_ylabel("较两阶段差值 (pp)", fontsize=8.0, fontweight="bold", color=NAVY)
    ax3.set_title("(c) 分天气状态增益（全态大幅下降）", fontsize=9.5, fontweight="bold", color=NAVY, loc="left", pad=6)

    # (d) 原版 run.py 12 月本地自测（12 例非盲测）
    ax4 = fig.add_axes([0.55, 0.11, 0.41, 0.32])
    _clean(ax4, "y")
    lbls = ["12月\nA站", "12月\nB站", "12月\nC站", "12月\n均值"]
    dec = s2["dec_by_site"]
    nv = [dec[s]["naive_nMAE_pct"] for s in ("A", "B", "C")] + [s2["dec_overall_naive_pct"]]
    sv = [dec[s]["solution_nMAE_pct"] for s in ("A", "B", "C")] + [s2["dec_overall_solution_pct"]]
    bx = np.arange(4)
    ax4.bar(bx - 0.17, nv, 0.32, color=LIGHT, edgecolor=GRAY, lw=0.6, label="昨日重放基准")
    ax4.bar(bx + 0.17, sv, 0.32, color=TEAL, label="Spectral-Bayes")
    for i, (a, b) in enumerate(zip(nv, sv)):
        ax4.text(i - 0.17, a + 0.07, f"{a:.2f}%", ha="center", va="bottom", fontsize=6.8, color="#4A5568")
        ax4.text(i + 0.17, b + 0.07, f"{b:.2f}%", ha="center", va="bottom", fontsize=7.0, color=TEAL, fontweight="bold")
    ax4.set_xticks(bx, lbls, fontsize=8.0)
    ax4.set_ylim(0, 4.10)
    ax4.set_ylabel("12 月自测 nMAE (%)", fontsize=8.0, fontweight="bold", color=NAVY)
    ax4.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", edgecolor=LIGHT)
    ax4.set_title("(d) 原版 run.py 12 月本地自测（12 例非盲测）", fontsize=9.5, fontweight="bold", color=NAVY, loc="left", pad=6)

    fig.savefig(FIG / "fig4_q3_diagnostics_and_case.png", dpi=240, facecolor="white")
    fig.savefig(FIG / "fig4_q3_diagnostics_and_case.pdf", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_fig3()
    make_fig4()
    print("OK: 已生成报告最新 Spectral-Bayes HMM 图 3 与图 4 (PNG/PDF)")
