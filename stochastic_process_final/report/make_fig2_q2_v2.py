#!/usr/bin/env python3
"""Generate Figure 2 for the Tongji experiment report (Q2 v3: 5 models x 2x3 cross scenarios)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TBL = ROOT / "q1_q2_pvod" / "tables" / "q2_v3"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "grid.linestyle": "--",
    "font.size": 9.3,
})

MODEL_ORDER = ["RidgeNWP", "LGBMNWP", "RidgeHist", "LGBMHist", "Theta"]
COLORS = {
    "RidgeNWP": "#4E7D5E",
    "LGBMNWP": "#8C525C",
    "RidgeHist": "#B8733E",
    "LGBMHist": "#C25134",
    "Theta": "#64748B",
}
MARKERS = {"RidgeNWP": "D", "LGBMNWP": "s", "RidgeHist": "o", "LGBMHist": "^", "Theta": "v"}


def main() -> None:
    cross = pd.read_csv(TBL / "cross_2x3_scenarios.csv")
    fc6 = pd.read_csv(ROOT / "q1_q2_pvod" / "outputs" / "q2_v3" / "ctx_6d" / "test_comparison_forecasts.csv",
                      parse_dates=["origin", "ds"])
    sub = fc6[fc6["origin"].astype(str).str.startswith("2019-06-07")]
    c_df = sub.pivot(index=["origin", "ds", "lead", "y"], columns="model", values="y_pred").reset_index().sort_values("ds")
    irr = pd.read_csv(ROOT / "q1_q2_pvod" / "tables" / "q2_v2" / "worst_window_5m.csv", parse_dates=["ds"])[["ds", "nwp_globalirrad"]]
    c_df = c_df.merge(irr, on="ds", how="left")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.10), gridspec_kw={"width_ratios": [1.0, 1.0, 1.32]})
    fig.subplots_adjust(left=0.052, right=0.955, top=0.71, bottom=0.18, wspace=0.28)

    xs = [0, 1, 2]
    xlbl = ["小窗\n3 天", "中窗\n6 天", "大窗\n14 天"]
    for ax, wgrp, title, ylim in [
        (axes[0], "small", "(a) 平稳天气 (8 窗)", (0.05, 1.66)),
        (axes[1], "large", "(b) 剧烈天气 (24 窗)", (0.20, 1.40)),
    ]:
        for m in MODEL_ORDER:
            ys = [float(cross[(cross.weather == wgrp) & (cross.context_days == cd) & (cross.model == m)].mae.iloc[0]) for cd in (3, 6, 14)]
            ls = "-" if "NWP" in m else "--"
            lw = 2.4 if m == "RidgeNWP" else 1.7
            ax.plot(xs, ys, color=COLORS[m], marker=MARKERS[m], markersize=5.2, linewidth=lw, linestyle=ls, label=m)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlbl, fontsize=8.5)
        ax.set_xlim(-0.22, 2.22)
        ax.set_ylim(*ylim)
        ax.set_ylabel("全天 MAE")
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#1B365D", pad=10)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Shared clean legend across panels (a)+(b)
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="upper center", bbox_to_anchor=(0.345, 0.885),
               ncol=5, frameon=False, fontsize=8.1, columnspacing=1.0, handlelength=1.9)

    # Panel (c): 2019-06-07 sudden clear day (6d context)
    ax = axes[2]
    ax2 = ax.twinx()
    t_idx = np.arange(len(c_df))
    ax2.fill_between(t_idx, 0, c_df["nwp_globalirrad"], color="#F4E4C8", alpha=0.65, label="预报辐照 (右轴)")
    ax2.set_ylim(0, 1280)
    ax2.set_ylabel("预报辐照度 (W/m²)", color="#8B6B43", fontsize=8.6)
    ax2.tick_params(axis="y", labelcolor="#8B6B43", labelsize=7.9)
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    m_rh = float(np.mean(np.abs(c_df["RidgeHist"] - c_df["y"])))
    m_rn = float(np.mean(np.abs(c_df["RidgeNWP"] - c_df["y"])))
    ax.plot(t_idx, c_df["y"], color="#1E293B", linewidth=2.0, label="实测功率", zorder=5)
    ax.plot(t_idx, c_df["RidgeHist"], color="#B8733E", linewidth=1.65, linestyle="--", label=f"RidgeHist ({m_rh:.3f})", zorder=4)
    ax.plot(t_idx, c_df["RidgeNWP"], color="#4E7D5E", linewidth=2.0, label=f"RidgeNWP ({m_rn:.3f})", zorder=6)
    tick_pos = [0, 24, 48, 72, 95]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([c_df["ds"].iloc[i].strftime("%H:%M") for i in tick_pos], fontsize=8.1)
    ax.set_xlabel("2019-06-07 17:45 起（中窗 6d，每 15 min）")
    ax.set_ylabel("功率（原单位）")
    ax.set_ylim(-0.08, 5.0)
    ax.set_title("(c) 骤晴日个例（预报准确捕获跃升）", fontsize=10.5, fontweight="bold", color="#1B365D", pad=10)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper left", frameon=True, facecolor="#FFFFFF",
              edgecolor="#E2E8F0", framealpha=0.92, fontsize=7.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)

    fig.suptitle("第二题：五种预测方法在 2×3 交叉场景（天气×输入窗口）下的表现及骤晴日个例",
                 fontsize=12.4, fontweight="bold", color="#0A2F5C", y=0.962)
    png_path = OUT / "fig2_q2_scenarios_and_case.png"
    pdf_path = OUT / "fig2_q2_scenarios_and_case.pdf"
    fig.savefig(png_path, dpi=300, facecolor="#FFFFFF")
    fig.savefig(pdf_path, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
