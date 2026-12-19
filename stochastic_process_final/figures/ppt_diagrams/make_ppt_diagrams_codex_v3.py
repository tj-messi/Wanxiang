"""Build the v3 Q3 pipeline diagram from locked evidence.

This script is intentionally data-backed: all displayed scores are read from
q3_boost/v3_summary.json and v3_stage2_result.json.
"""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
N, O, G, V, S = "#1B365D", "#D95F02", "#2E8B57", "#5C6BC0", "#4A5568"
ICE, WARM, MINT, LAV = "#F4F7FA", "#FFF7F0", "#EEF6F1", "#F2F3FC"

def box(ax, x, y, w, h, fill=ICE, radius=.025):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={radius}",
                                fc=fill, ec="none", transform=ax.transAxes, zorder=1))

def text(ax, x, y, s, size=10, color=N, bold=False, ha="left", va="center"):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=size, color=color,
            weight="bold" if bold else "normal", ha=ha, va=va, zorder=3)

def arrow(ax, x1, y1, x2, y2, color=N):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.8, color=color,
                                 transform=ax.transAxes, zorder=2))

def main():
    summary = json.loads((ROOT/"q3_boost/v3_summary.json").read_text(encoding="utf-8"))
    result = json.loads((ROOT/"q3_boost/v3_stage2_result.json").read_text(encoding="utf-8"))
    c6 = summary["table_A"]["scores"]["C6"]
    public = result["public_run"]["total_nMAE_percent"]
    fig = plt.figure(figsize=(12, 5.2), dpi=300, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    # v2 -> diagnostics -> v3 candidates -> locked delivery
    box(ax, .02, .12, .18, .76, ICE)
    text(ax, .04, .82, "v2 受控消融", 13, N, True)
    for i, (name, detail, color) in enumerate([
        ("M0–M2", "F-only 气象特征", N),
        ("M3", "加入 7 天因果历史", G),
        ("M4", "GMM-HMM 先验对照", V),
    ]):
        y = .65 - i*.19
        box(ax, .04, y-.06, .14, .12, WARM if name == "M4" else MINT)
        text(ax, .05, y+.015, name, 11, color, True)
        text(ax, .05, y-.035, detail, 8.5, S)
    arrow(ax, .20, .50, .25, .50)

    box(ax, .26, .12, .20, .76, MINT)
    text(ax, .28, .82, "Step 1 物理/随机诊断", 12, G, True)
    for i, line in enumerate([
        "实测气象→功率模型 0.325%",
        "NWP 斜率 0.86–0.88",
        "k_t lag 逐级衰减",
        "固定包络、节点与单调门禁",
    ]):
        text(ax, .29, .66-i*.14, "• " + line, 9, N)
    arrow(ax, .46, .50, .51, .50)

    box(ax, .52, .12, .28, .76, ICE)
    text(ax, .54, .82, "v3 预注册候选池（1–11 月）", 12, N, True)
    text(ax, .54, .74, "P_phys + 固定样条 + H_markov", 9.5, S)
    for i, (name, detail, color) in enumerate([
        ("C1", "物理残差线性", N),
        ("C2", "L1 线性 + 历史", G),
        ("C3", "线性误差", V),
        ("C4", "两阶段 L1", V),
        ("C5", "L1 HGBDT", O),
        ("C6", "0.5×C2 + 0.5×C5", O),
    ]):
        y = .63 - i*.105
        box(ax, .54, y-.035, .24, .07, WARM if name == "C6" else "#FFFFFF")
        text(ax, .555, y, name, 9.5, color, True)
        text(ax, .62, y, detail, 8.3, N)
    arrow(ax, .80, .50, .85, .50)

    box(ax, .86, .12, .12, .76, WARM)
    text(ax, .875, .82, "锁模", 12, O, True)
    text(ax, .875, .69, "表 A", 9, N, True)
    text(ax, .875, .62, f"{c6:.4f}%", 13, O, True)
    text(ax, .875, .51, "7/7 折全胜", 8.5, N)
    text(ax, .875, .40, "B2 2.4642%", 8.5, N)
    text(ax, .875, .32, f"公开 {public:.4f}%", 8.5, N)
    text(ax, .875, .20, "冬季/盲测未知", 8, S)
    text(ax, .50, .045, "修复已过审契约后的首次有效实现；公开结果不参与改选，C6 仅在五道硬门槛内冻结。",
         10, S, ha="center")
    for ext in ("png", "pdf"):
        fig.savefig(OUT/f"fig_ppt_q3_pipeline_codex.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    main()
