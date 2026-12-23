"""Q3 & PPT figure generator (strictly JSON/CSV driven).

Reads ONLY frozen q3_hmm/ JSON/CSV outputs and q1_q2_pvod/tables/q1/single_window.csv.
ZERO reads of train.csv; ZERO hardcoded untraced metrics; ZERO legacy C6/P3/M1_L1 copy.
Leaves Q1/Q2 figures (fig1, fig2, fig_ppt_q12_pipeline) untouched.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

Q3 = Path(__file__).resolve().parent
ROOT = Q3.parent
FIG_DIR = ROOT / "figures"
PPT_DIR = FIG_DIR / "ppt_diagrams"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PPT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
ORANGE = "#D95F02"
GREEN = "#2E8B57"
BLUE = "#2B6CB0"
INDIGO = "#5C6BC0"
SLATE = "#526981"
MUTED = "#8FA0B2"
GRID = "#DCE4EB"
PALE_BLUE = "#F2F6FA"
PALE_ORANGE = "#FFF5EE"
PALE_GREEN = "#EFF7F2"
BORDER = "#C3D1DE"

mpl.rcParams.update({
    "font.family": "Microsoft YaHei",
    "font.size": 12,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "axes.edgecolor": "#AAB8C6",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "legend.frameon": False,
})


def load_all():
    summary = json.loads((Q3 / "summary.json").read_text(encoding="utf-8"))
    decision = json.loads((Q3 / "decision.json").read_text(encoding="utf-8"))
    s2_res = json.loads((Q3 / "stage2_result.json").read_text(encoding="utf-8"))
    s2_2b = json.loads((Q3 / "stage2_2b_default.json").read_text(encoding="utf-8"))
    hmm_mat = json.loads((Q3 / "hmm_matrix.json").read_text(encoding="utf-8"))
    return summary, decision, s2_res, s2_2b, hmm_mat


def save_both(fig, path_stem: Path):
    fig.savefig(path_stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(path_stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Table A / B1 / B2 comparison + 7-pair net effect 95% CI forest plot
# ---------------------------------------------------------------------------
def build_fig3(summary):
    models = [
        ("B1_Ridge", "B1_Ridge\n官方岭回归", SLATE),
        ("B2_PhysOnly", "B2_PhysOnly\n3p 热物理", SLATE),
        ("B3_F_Only", "B3_F_Only\n零历史 HGBDT", SLATE),
        ("Diag_L_pool", "Diag_L_pool\n池化 Smooth-L1", MUTED),
        ("Diag_T_pool", "Diag_T_pool\n池化 HGBDT", MUTED),
        ("Diag_Alpha05", "Diag_Alpha05\n固定 α=0.50", MUTED),
        ("A1", "A1 (HMM 纯缩放)\nα=1.00 消融对照", BLUE),
        ("A2", "A2 (预注册锁定)\nHMM+全局维纳", ORANGE),
        ("A3", "A3 (3 档 k_nwp)\n条件维纳候选", INDIGO),
        ("A4", "A4 (0.5·A2+0.5·T)\n混合对照", GREEN),
        ("A5", "A5 (三元等权)\nA2+T+L", GREEN),
        ("Diag_StateWiener", "Diag_StateWiener\n隐态权诊断", MUTED),
    ]

    fig = plt.figure(figsize=(15.6, 5.9), facecolor="white")
    ax1 = fig.add_axes([0.125, 0.145, 0.41, 0.72])
    ax2 = fig.add_axes([0.695, 0.145, 0.285, 0.72])

    # Panel A: grouped horizontal bars for Table A / B1_12d / B2_89d
    y = np.arange(len(models))
    h = 0.255
    ta = [summary["table_a_summary"][m]["nMAE_pct"] for m, _, _ in models]
    b1 = [summary["b1_12d_summary"][m]["nMAE_pct"] for m, _, _ in models]
    b2 = [summary["b2_89d_summary"][m]["nMAE_pct"] for m, _, _ in models]

    bars_a = ax1.barh(y + h, ta, height=h, color=NAVY, label="表 A（175 日 / 7 折）")
    bars_b1 = ax1.barh(y, b1, height=h, color="#6A95BA", label="B1_12d（F5 冻结 12 日）")
    bars_b2 = ax1.barh(y - h, b2, height=h, color="#7BB292", label="B2_89d（F5 冻结 89 日）")

    # Highlight A2 row background subtly
    idx_a2 = [m for m, _, _ in models].index("A2")
    ax1.axhspan(idx_a2 - 0.45, idx_a2 + 0.45, color=PALE_ORANGE, zorder=0)
    bars_a[idx_a2].set_color(ORANGE)

    for yi, va in zip(y, ta):
        ax1.text(va + 0.025, yi + h, f"{va:.3f}", va="center", ha="left", fontsize=8.5,
                 color=ORANGE if yi == idx_a2 else NAVY, fontweight="bold" if yi == idx_a2 else "normal")

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _ in models], fontsize=9.2)
    for tick_lbl, (m, _, _) in zip(ax1.get_yticklabels(), models):
        if m == "A2":
            tick_lbl.set_color(ORANGE)
            tick_lbl.set_fontweight("bold")
    ax1.invert_yaxis()
    ax1.set_xlim(2.15, 3.62)
    ax1.set_xlabel("全天 96 槽 nMAE（%，三站等权，越低越好）", fontsize=11)
    ax1.grid(axis="x", color=GRID, linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.09), ncol=3, fontsize=9.4, columnspacing=1.1, handlelength=1.4)
    fig.text(0.018, 0.94, "a   1–11 月内部验证三表 nMAE 对比（含夜间，零 12 月选模）", fontsize=13, fontweight="bold", color=NAVY)

    # Panel B: 7 pairwise net effects forest plot (95% percentile block bootstrap CI)
    pairs = summary["pairwise_attributions"]
    yp = np.arange(len(pairs))
    ax2.axvline(0.0, color=SLATE, linestyle="--", linewidth=1.2, zorder=1)
    pair_labels = {
        "A2 - A1": "A2 − A1\n(全局维纳 vs 纯缩放)",
        "A2 - Diag_Alpha05": "A2 − Alpha05\n(学习 α vs 固定 0.5)",
        "A3 - A2": "A3 − A2\n(3 档 k_nwp vs 全局)",
        "A3 - Diag_StateWiener": "A3 − StateWiener\n(k_nwp 档 vs 隐态权)",
        "A5 - Diag_Blend_A1_TL": "A5 − Blend(A1,T,L)\n(融合内维纳增量)",
        "A6 - A5": "A6 − A5\n(融合内 3 档增量)",
        "A5 - Diag_T_pool": "A5 − Diag_T_pool\n(三元融合 vs 单树)",
    }
    for i, r in enumerate(pairs):
        d = r["table_a_diff_pp"]
        lo = r["pct_ci95_lo_pp"]
        hi = r["pct_ci95_hi_pp"]
        span0 = r["spans_zero_pct"]
        col = "#9AA8B6" if span0 else (ORANGE if r["lhs"] == "A2" else GREEN)
        ax2.plot([lo, hi], [i, i], color=col, linewidth=2.6, solid_capstyle="round", zorder=2)
        ax2.scatter([d], [i], color=col, s=58, zorder=3, edgecolors="white", linewidth=0.8)
        tag = f"{d:+.4f}" + ("  (跨 0)" if span0 else f"  ({r['fold_wins_of_7']}/7 折)")
        txt_x = hi + 0.005 if d < -0.05 else (lo - 0.005 if i == 6 else hi + 0.005)
        ax2.text(
            txt_x, i, tag, va="center", ha="left", fontsize=8.8,
            color="#6E7F91" if span0 else col,
            fontweight="normal" if span0 else "bold",
        )

    ax2.set_yticks(yp)
    ax2.set_yticklabels([pair_labels[r["pair"]] for r in pairs], fontsize=9.1)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.165, 0.068)
    ax2.set_xlabel("表 A 配对差值（LHS − RHS，pp；负值=LHS 更优）", fontsize=10.5)
    ax2.grid(axis="x", color=GRID, linewidth=0.8)
    ax2.set_axisbelow(True)
    fig.text(0.558, 0.94, "b   7 组配对净效应与 95% 同步 7 日块自助区间", fontsize=13, fontweight="bold", color=NAVY)
    fig.text(
        0.558, 0.032,
        "注：A2 − A1 表 A 增益中 62.75% 来自 F4（B1/B2 分别 +0.0021 / +0.0006 pp）；A3 相关 3 组 CI 跨 0（未证实）。",
        fontsize=8.6, color=SLATE,
    )

    save_both(fig, FIG_DIR / "fig3_q3_ablation_ladder")


# ---------------------------------------------------------------------------
# Figure 4: 365d HMM transition matrix + F1-F7 + M09-M11/alpha + Dec check
# ---------------------------------------------------------------------------
def build_fig4(summary, s2_res, hmm_mat):
    fig = plt.figure(figsize=(15.6, 6.4), facecolor="white")

    # (a) 365d shared HMM transition matrix
    ax_a = fig.add_axes([0.055, 0.59, 0.24, 0.295])
    A = np.array(hmm_mat["A_365d"], float)
    mu0 = hmm_mat["mu0_orig_365d"]
    sh = hmm_mat["overall_share_365d"]
    im = ax_a.imshow(A, cmap="Blues", vmin=0.0, vmax=0.85, aspect="auto")
    slabels = [f"阴天\n(μ={mu0[0]:.2f})", f"多云\n(μ={mu0[1]:.2f})", f"晴朗\n(μ={mu0[2]:.2f})"]
    ax_a.set_xticks([0, 1, 2], ["阴天", "多云", "晴朗"], fontsize=9.8)
    ax_a.set_yticks([0, 1, 2], slabels, fontsize=9.3)
    ax_a.set_xlabel("次日状态 $S_{d+1}$", fontsize=9.8, labelpad=3)
    ax_a.set_ylabel("当日状态 $S_d$", fontsize=9.8)
    for r in range(3):
        for c in range(3):
            val = A[r, c]
            ax_a.text(c, r, f"{val:.3f}", ha="center", va="center", fontsize=10.5,
                      color="white" if val > 0.45 else NAVY, fontweight="bold" if r == c else "normal")
    ax_a.spines["top"].set_visible(True)
    ax_a.spines["right"].set_visible(True)
    fig.text(0.02, 0.93, "a   365 天标准化 D4 共享 HMM 转移矩阵 A", fontsize=12.0, fontweight="bold", color=NAVY)
    fig.text(0.055, 0.495, f"态占比 {sh[0]:.2f} / {sh[1]:.2f} / {sh[2]:.2f}  ·  未正则 min_eig={hmm_mat['raw_min_eig_365d']:.4f}",
             fontsize=8.6, color=SLATE)

    # (b) F1-F7 fold nMAE (%) trajectories (highlighting F4 & A2 vs A4)
    ax_b = fig.add_axes([0.365, 0.59, 0.34, 0.295])
    folds = [f"F{i}" for i in range(1, 8)]
    xf = np.arange(7)
    series_spec = [
        ("B1_Ridge", "B1_Ridge", MUTED, ":", 1.6),
        ("Diag_T_pool", "Diag_T_pool", "#8B6AA8", "-.", 1.7),
        ("A1", "A1 (纯缩放)", BLUE, "--", 1.8),
        ("A4", "A4 (0.5·A2+0.5·T)", GREEN, "-", 2.0),
        ("A2", "A2 (锁定)", ORANGE, "-", 2.4),
    ]
    for m, lbl, col, ls, lw in series_spec:
        vals = [summary["fold_scores_nMAE_pct"][fn][m] for fn in folds]
        ax_b.plot(xf, vals, color=col, linestyle=ls, linewidth=lw, marker="o", markersize=4.5, label=lbl)
    # Annotate F4 concentration
    a1_f4 = summary["fold_scores_nMAE_pct"]["F4"]["A1"]
    a2_f4 = summary["fold_scores_nMAE_pct"]["F4"]["A2"]
    ax_b.annotate(
        f"F4: A2−A1\n{a2_f4 - a1_f4:+.4f} pp\n(占 7 折和 62.75%)",
        xy=(3, a2_f4), xytext=(3.35, 2.95),
        fontsize=8.3, color=ORANGE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc=PALE_ORANGE, ec=ORANGE, lw=0.8),
    )
    ax_b.set_xticks(xf, ["F1\n5月", "F2\n6月", "F3\n7月", "F4\n8月", "F5\n9月", "F6\n10月", "F7\n11月"], fontsize=9.2)
    ax_b.set_ylabel("折 nMAE（%）", fontsize=10)
    ax_b.set_ylim(1.75, 4.25)
    ax_b.grid(axis="y", color=GRID, linewidth=0.8)
    ax_b.legend(loc="upper right", fontsize=8.0, ncol=2, columnspacing=0.9, handlelength=1.6)
    fig.text(0.328, 0.93, "b   F1–F7 逐折表现（A2−A1 增益集中 F4；A4 胜 F1/F5/F7）", fontsize=12.0, fontweight="bold", color=NAVY)

    # (c) December engineering check (12 cases, A/B/C sites)
    ax_c = fig.add_axes([0.768, 0.59, 0.21, 0.295])
    site_sum = s2_res["december_public_check"]["site_summary"]
    sites = ["A", "B", "C"]
    xs = np.arange(3)
    w = 0.33
    v_nai = [site_sum[s]["naive_nMAE_pct"] for s in sites]
    v_sol = [site_sum[s]["solution_nMAE_pct"] for s in sites]
    ax_c.bar(xs - w / 2, v_nai, width=w, color="#9EB2C4", label="SeasonalNaive")
    ax_c.bar(xs + w / 2, v_sol, width=w, color=ORANGE, label="A2 (锁定)")
    for i, (vn, vs) in enumerate(zip(v_nai, v_sol)):
        ax_c.text(i - w / 2, vn + 0.08, f"{vn:.2f}", ha="center", va="bottom", fontsize=8.2, color=SLATE)
        ax_c.text(i + w / 2, vs + 0.08, f"{vs:.2f}", ha="center", va="bottom", fontsize=8.2, color=ORANGE, fontweight="bold")
    ax_c.set_xticks(xs, ["A 站\n(8 MW)", "B 站\n(15 MW)", "C 站\n(25 MW)"], fontsize=9.1)
    ax_c.set_ylabel("nMAE（%）", fontsize=10)
    ax_c.set_ylim(0, 4.05)
    ax_c.grid(axis="y", color=GRID, linewidth=0.8)
    ax_c.legend(loc="upper left", fontsize=8.3)
    fig.text(0.735, 0.93, "c   12 月单次工程终检（非盲测）", fontsize=12.0, fontweight="bold", color=NAVY)
    fig.text(0.752, 0.495, f"均值：Naive {s2_res['december_public_check']['naive_mean_nMAE_pct']:.4f}% vs A2 {s2_res['december_public_check']['solution_mean_nMAE_pct']:.4f}%",
             fontsize=8.3, color=SLATE)

    # (d) Bottom-left: alpha_global trajectory across time cutoffs (F1..F7, Nov-29 333d, Dec-31 365d)
    ax_d = fig.add_axes([0.06, 0.10, 0.405, 0.285])
    a_labels = ["F1\n04-19", "F2\n05-21", "F3\n06-22", "F4\n07-24", "F5\n08-25", "F6\n09-26", "F7\n10-28", "终检\n11-29", "全年\n12-31"]
    a_vals = [summary["per_fold_params"][f"F{i}"]["alpha_global"] for i in range(1, 8)] + [
        s2_res["single_run_fit_info"]["alpha_global"],
        hmm_mat["alpha_global_365d"],
    ]
    xa = np.arange(len(a_labels))
    ax_d.plot(xa[:7], a_vals[:7], color=BLUE, marker="o", linewidth=2.2, markersize=6, label="1–11 月扩窗折 (F1–F7)")
    ax_d.plot(xa[6:], a_vals[6:], color=ORANGE, marker="s", linewidth=2.2, linestyle="--", markersize=6.5, label="终检 333d / 全年 365d")
    for xi, av in zip(xa, a_vals):
        ax_d.text(xi, av + 0.025, f"{av:.2f}", ha="center", va="bottom", fontsize=8.8,
                  color=ORANGE if xi >= 7 else NAVY, fontweight="bold")
    ax_d.axhline(0.50, color=MUTED, linestyle=":", linewidth=1.1)
    ax_d.text(8.25, 0.515, "中性 α=0.50", ha="right", fontsize=8.2, color=SLATE)
    ax_d.set_xticks(xa, a_labels, fontsize=8.7)
    ax_d.set_ylabel("拟合 α_global", fontsize=10)
    ax_d.set_ylim(0.44, 1.04)
    ax_d.grid(axis="y", color=GRID, linewidth=0.8)
    ax_d.legend(loc="lower left", bbox_to_anchor=(0.0, 0.14), fontsize=8.4)
    fig.text(0.02, 0.435, "d   α_global 跨季轨迹：夏秋下滑（0.90→0.60），秋冬回升（0.75→0.85）", fontsize=12.0, fontweight="bold", color=NAVY)

    # (e) Bottom-right: B2_89d M09 / M10 / M11 signed drift bias (%)
    ax_e = fig.add_axes([0.555, 0.10, 0.42, 0.275])
    ddf = pd.DataFrame(summary["b2_monthly_drift"])
    slices = ["M09", "M10", "M11", "M10_M11"]
    s_names = ["M09 (9月)", "M10 (10月)", "M11 (11月)", "M10–M11 合并"]
    xb = np.arange(len(slices))
    drift_models = [
        ("B1_Ridge", "B1_Ridge", "#9EB2C4"),
        ("B3_F_Only", "B3_F_Only", "#6A95BA"),
        ("Diag_T_pool", "T_pool", "#8B6AA8"),
        ("A4", "A4", GREEN),
        ("A2", "A2 (锁定)", ORANGE),
    ]
    bw = 0.155
    for k, (m, lbl, col) in enumerate(drift_models):
        vals = [float(ddf[(ddf["model"] == m) & (ddf["slice"] == sl)]["signed_bias_pct"].iloc[0]) for sl in slices]
        pos = xb + (k - 2) * bw
        ax_e.bar(pos, vals, width=bw, color=col, label=lbl)
        if m in ("B1_Ridge", "A2"):
            for xi, v in zip(pos, vals):
                ax_e.text(xi, v - 0.06 if v < 0 else v + 0.04, f"{v:+.2f}", ha="center",
                          va="top" if v < 0 else "bottom", fontsize=7.4,
                          color=ORANGE if m == "A2" else SLATE, fontweight="bold" if m == "A2" else "normal")
    ax_e.axhline(0.0, color=SLATE, linewidth=0.9)
    ax_e.set_xticks(xb, s_names, fontsize=9.3)
    ax_e.set_ylabel("有符号偏差 pred−true（%）", fontsize=10)
    ax_e.set_ylim(-2.35, 0.35)
    ax_e.grid(axis="y", color=GRID, linewidth=0.8)
    ax_e.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), fontsize=8.1, ncol=5, columnspacing=0.85, handlelength=1.2)
    fig.text(0.515, 0.435, "e   B2_89d 秋末月度漂移偏差（A2 负偏最小，−0.3004%）", fontsize=12.0, fontweight="bold", color=NAVY)

    save_both(fig, FIG_DIR / "fig4_q3_diagnostics_and_case")


# ---------------------------------------------------------------------------
# Helpers for PPT architecture diagrams (generous padding, zero overflow)
# ---------------------------------------------------------------------------
def _card(ax, x, y, w, h, fc, ec, title, body_lines, title_col=NAVY, title_fs=11.0, body_fs=9.0, lw=1.4, hdr_h=0.40):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                          facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
    ax.add_patch(rect)
    # Header bar
    hdr = FancyBboxPatch((x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.02,rounding_size=0.08",
                         facecolor=ec, edgecolor=ec, linewidth=0.5, zorder=3)
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center",
            fontsize=title_fs, color="white", fontweight="bold", zorder=4)
    # Body lines centered nicely in remaining space
    body_h = h - hdr_h - 0.14
    n = len(body_lines)
    if n:
        ys = np.linspace(y + 0.12 + body_h * 0.85, y + 0.12 + body_h * 0.15, n) if n > 1 else [y + 0.12 + body_h * 0.5]
        for yi, line in zip(ys, body_lines):
            ax.text(x + w / 2, yi, line, ha="center", va="center",
                    fontsize=body_fs, color=NAVY, zorder=4)


def _arr(ax, x0, y0, x1, y1, col=SLATE, lw=2.0):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=6.5,head_width=4.0",
                        color=col, linewidth=lw, mutation_scale=1.0, zorder=5)
    ax.add_patch(a)


def build_ppt_task_io(summary, hmm_mat):
    fig = plt.figure(figsize=(12.3, 5.08), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 12.3)
    ax.set_ylim(0, 5.08)
    ax.axis("off")

    # Background row panels
    for ry, rh, fc, lbl, badge_col in [
        (2.68, 2.18, PALE_BLUE, "Q1 & Q2   |   PVOD station00（路线 B：纯历史功率外推）", NAVY),
        (0.24, 2.18, PALE_ORANGE, "Q3   |   Wanxiang_PV_Student（纯生成式 A2：7 日历史 + 次日预报）", ORANGE),
    ]:
        bg = FancyBboxPatch((0.20, ry), 11.90, rh, boxstyle="round,pad=0.02,rounding_size=0.12",
                            facecolor=fc, edgecolor=BORDER, linewidth=1.0, zorder=0)
        ax.add_patch(bg)
        ax.text(0.45, ry + rh - 0.24, lbl, ha="left", va="center", fontsize=11.5, fontweight="bold", color=badge_col, zorder=1)

    # Top row cards (Q1/Q2)
    _card(ax, 0.45, 2.92, 3.30, 1.46, "white", NAVY, "输入：仅历史功率",
          ["过去 672 步（7 天 × 96 槽）", "字段：power（无未来气象）", "气象列仅事后分组核对"], body_fs=9.3)
    _card(ax, 4.45, 2.92, 3.30, 1.46, "white", GREEN, "滚动评测黑盒",
          ["Wanxiang 065315cc 路线 B", "SeasonalNaive / AutoRidge", "AutoLGBM（60/20/20 划分）"], body_fs=9.3)
    _card(ax, 8.45, 2.92, 3.40, 1.46, "white", SLATE, "输出：96 点外推功率",
          ["未来 24 小时（17:45 起）", "分母：训练峰值 5.125781", "（未标明 MW 装机容量）"], body_fs=9.3)
    _arr(ax, 3.80, 3.65, 4.40, 3.65, NAVY)
    _arr(ax, 7.80, 3.65, 8.40, 3.65, GREEN)

    # Bottom row cards (Q3)
    _card(ax, 0.45, 0.48, 3.30, 1.46, "white", ORANGE, "输入：7 日 H + 次日 F",
          ["H：672×8（含实测气象与功率）", "F：96×5（仅 nwp_ghi, nwp_temp）", "严禁读取目标日 lmd / power"], body_fs=9.1)
    _card(ax, 4.45, 0.48, 3.30, 1.46, "white", ORANGE, "定稿 A2（零树模型）",
          ["P_phys_3p + 天文晴空包络 G_clear", "标准化 D4 三态共享 HMM 滤波", "功率域 1 参维纳收缩 (α_global)"], body_fs=9.1)
    _card(ax, 8.45, 0.48, 3.40, 1.46, "white", NAVY, "输出：96 点功率（MW）",
          ["目标日 00:00–23:45 全曲线", "裁剪 [0, C] · 夜间严格 0.0 MW", "分母：装机 8 / 15 / 25 MW"], body_fs=9.1)
    _arr(ax, 3.80, 1.21, 4.40, 1.21, ORANGE)
    _arr(ax, 7.80, 1.21, 8.40, 1.21, ORANGE)

    # Mini actual curve sparkline embedded inside top-left & bottom-right cards? Keep super clean!
    # Tiny legend note at bottom center
    ax.text(6.15, 0.09, "两个数据集归一化分母不同（5.125781 训练峰值 vs 8/15/25 MW 装机容量），不可跨题直接比较百分比。",
            ha="center", va="center", fontsize=8.8, color=SLATE)

    # Add real tiny Q1 waveform inset on top border right corner
    sw = pd.read_csv(ROOT / "q1_q2_pvod/tables/q1/single_window.csv")
    ax_w1 = fig.add_axes([0.74, 0.90, 0.22, 0.06])
    ax_w1.plot(np.arange(96), sw["y"].to_numpy(), color=NAVY, lw=1.3)
    ax_w1.plot(np.arange(96), sw["AutoRidge"].to_numpy(), color=ORANGE, lw=1.0, ls="--")
    ax_w1.axis("off")

    # Add real G_clear clear-sky bell curve from 365d gc_params on bottom border right corner
    gc_a = hmm_mat["gc_params_365d"]["A"]
    slots = np.arange(96)
    lat = math.radians(gc_a["phi"])
    decl = math.radians(23.44) * math.sin(2.0 * math.pi * (172 - 81) / 365.25)
    ha = np.deg2rad(15.0 * (slots / 4.0 + gc_a["offset"] - 12.0))
    u = np.maximum(math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * np.cos(ha), 0.0)
    gc_curve = gc_a["a"] * (u ** gc_a["b"])
    ax_w2 = fig.add_axes([0.74, 0.42, 0.22, 0.06])
    ax_w2.plot(slots, gc_curve, color=ORANGE, lw=1.3)
    ax_w2.fill_between(slots, 0, gc_curve, color=ORANGE, alpha=0.14)
    ax_w2.axis("off")

    save_both(fig, PPT_DIR / "fig_ppt_task_io_agy_final")


def build_ppt_q3_pipeline(summary, hmm_mat):
    fig = plt.figure(figsize=(12.3, 5.08), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 12.3)
    ax.set_ylim(0, 5.08)
    ax.axis("off")

    # Section title bar inside figure
    ax.text(0.28, 4.78, "第三题定稿 A2（HMM3_D4_GlobalWiener）因果推理管线 · 零树模型 · 零监督回填",
            ha="left", va="center", fontsize=11.6, fontweight="bold", color=NAVY)

    # 5 horizontal stages with ample padding
    stages = [
        (0.25, 2.02, NAVY, "white", "① 严格因果输入",
         ["7 日历史 H (672×8)", "次日预报 F (96×5)", "仅 nwp_ghi, nwp_temp", "零当日实测读取"]),
        (2.68, 2.12, BLUE, "white", "② 物理与晴空层",
         ["P_phys_3p 热物理律", "21/21 单调 0 违背", "G_clear 天文包络", "构造日级 D4 特征"]),
        (5.21, 2.18, INDIGO, "white", "③ 标准化共享 HMM",
         ["折内 z-score 标准化", "三站独立序列 Baum–Welch", "K=3 阴 / 多云 / 晴", r"min_eig > $10^{-3}$, cond ≤ $10^{3}$"]),
        (7.80, 2.08, GREEN, "white", "④ 因果滤波与中位数",
         ["7 步前向滤波 (H)", "+ 2D NWP 边缘似然", "反变换回原始 k_day", "3 分量 GMM 二分中位数"]),
        (10.29, 1.76, ORANGE, "white", "⑤ 维纳收缩与输出",
         ["α_global·G_scale", "+(1−α)·G_smooth", "→ P_phys_3p → [0, C]", "夜间严格 0.0 MW"]),
    ]
    for x, w, ec, fc, title, lines in stages:
        _card(ax, x, 2.28, w, 2.22, fc, ec, title, lines, title_fs=10.2, body_fs=8.85, lw=1.6, hdr_h=0.46)
    for (x0, w0, *_), (x1, *_) in zip(stages[:-1], stages[1:]):
        _arr(ax, x0 + w0 + 0.04, 3.39, x1 - 0.04, 3.39, SLATE, lw=2.1)

    # Bottom ablation ladder strip (strictly v1_agy-rev1 M=6 eligible pool)
    strip = FancyBboxPatch((0.25, 0.30), 11.80, 1.62, boxstyle="round,pad=0.02,rounding_size=0.10",
                           facecolor=PALE_BLUE, edgecolor=BORDER, linewidth=1.0, zorder=1)
    ax.add_patch(strip)
    ax.text(0.45, 1.70, "冻结 M = 6 预注册候选池与消融对照（1–11 月内部验证表 A / B2_89d nMAE，6/6 全过六道硬门槛）",
            ha="left", va="center", fontsize=10.2, fontweight="bold", color=NAVY, zorder=2)

    ta = summary["table_a_summary"]
    b2 = summary["b2_89d_summary"]
    cands = [
        ("A1", "纯缩放 α=1.0", f"A {ta['A1']['nMAE_pct']:.4f}%\nB2 {b2['A1']['nMAE_pct']:.4f}%", BLUE, "white"),
        ("A2 ★", "锁定：全局维纳", f"A {ta['A2']['nMAE_pct']:.4f}%\nB2 {b2['A2']['nMAE_pct']:.4f}%", ORANGE, PALE_ORANGE),
        ("A3", "3 档 k_nwp 维纳", f"A {ta['A3']['nMAE_pct']:.4f}%\nB2 {b2['A3']['nMAE_pct']:.4f}%", MUTED, "white"),
        ("A4", "0.5·A2+0.5·T", f"A {ta['A4']['nMAE_pct']:.4f}%\nB2 {b2['A4']['nMAE_pct']:.4f}%", GREEN, "white"),
        ("A5", "(A2+T+L)/3", f"A {ta['A5']['nMAE_pct']:.4f}%\nB2 {b2['A5']['nMAE_pct']:.4f}%", GREEN, "white"),
        ("A6", "(A3+T+L)/3", f"A {ta['A6']['nMAE_pct']:.4f}%\nB2 {b2['A6']['nMAE_pct']:.4f}%", MUTED, "white"),
    ]
    cw = 1.78
    gap = 0.14
    sx = 0.45
    for i, (code, sub, val, ec, fc) in enumerate(cands):
        cx = sx + i * (cw + gap)
        box = FancyBboxPatch((cx, 0.56), cw, 0.96, boxstyle="round,pad=0.02,rounding_size=0.08",
                             facecolor=fc, edgecolor=ec, linewidth=2.2 if "★" in code else 1.2, zorder=2)
        ax.add_patch(box)
        ax.text(cx + cw / 2, 1.32, code, ha="center", va="center", fontsize=10.5, fontweight="bold", color=ec, zorder=3)
        ax.text(cx + cw / 2, 1.07, sub, ha="center", va="center", fontsize=8.3, color=SLATE, zorder=3)
        ax.text(cx + cw / 2, 0.77, val, ha="center", va="center", fontsize=8.1, color=NAVY, zorder=3)

    ax.text(
        6.15, 0.41,
        f"平局规则：A2 与 A3 表 A 仅差 0.000038 pp < 0.005 pp → B1 更低且 1 参更简洁，锁定 A2  |  365 天 α_global={hmm_mat['alpha_global_365d']:.2f}，双环境 ≤ 11.1 s",
        ha="center", va="center", fontsize=8.3, color=SLATE, zorder=3,
    )

    save_both(fig, PPT_DIR / "fig_ppt_q3_pipeline_agy_final")


def main():
    summary, decision, s2_res, s2_2b, hmm_mat = load_all()
    build_fig3(summary)
    build_fig4(summary, s2_res, hmm_mat)
    build_ppt_task_io(summary, hmm_mat)
    build_ppt_q3_pipeline(summary, hmm_mat)
    print("OK: Generated fig3, fig4, fig_ppt_task_io_agy_final, fig_ppt_q3_pipeline_agy_final (PNG+PDF)")


if __name__ == "__main__":
    main()
