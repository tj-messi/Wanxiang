#!/usr/bin/env python3
"""Generate Figure 2 for the Tongji experiment report (Q2 v2: 5 models x 2 scenarios + worst case)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TBL = ROOT / "q1_q2_pvod" / "tables" / "q2_v2"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Clean academic Tongji Blue + Warm Accent palette (legible in color & print)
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
    "font.size": 9.5,
})

MODEL_ORDER = ["AutoRidge", "Theta", "AutoLGBM", "RidgeNWP", "LGBMNWP"]
COLORS = {
    "AutoRidge": "#1D5FA7",
    "Theta": "#64748B",
    "AutoLGBM": "#94A3B8",
    "RidgeNWP": "#C25134",
    "LGBMNWP": "#B8733E",
}
LABELS = {
    "AutoRidge": "AutoRidge",
    "Theta": "Theta",
    "AutoLGBM": "AutoLGBM",
    "RidgeNWP": "RidgeNWP",
    "LGBMNWP": "LGBMNWP",
}


def main() -> None:
    w_df = pd.read_csv(TBL / "weather_scenarios.csv")
    h_df = pd.read_csv(TBL / "horizon_scenarios.csv")
    c_df = pd.read_csv(TBL / "worst_window_5m.csv", parse_dates=["ds"])
    meta = json.loads((TBL / "summary_q2_v2.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.15), gridspec_kw={"width_ratios": [1.05, 1.0, 1.32]})
    fig.subplots_adjust(left=0.05, right=0.955, top=0.80, bottom=0.19, wspace=0.28)

    # Panel (a): Weather scenarios (small vs large) MAE for 5 models
    ax = axes[0]
    x = np.arange(len(MODEL_ORDER))
    bw = 0.36
    s_vals = [float(w_df[(w_df.weather == "small") & (w_df.model == m)].mae.iloc[0]) for m in MODEL_ORDER]
    l_vals = [float(w_df[(w_df.weather == "large") & (w_df.model == m)].mae.iloc[0]) for m in MODEL_ORDER]
    b1 = ax.bar(x - bw / 2, s_vals, bw, color="#4E7D5E", edgecolor="none", label="平稳天气 (8 窗)")
    b2 = ax.bar(x + bw / 2, l_vals, bw, color="#C25134", edgecolor="none", label="剧烈天气 (24 窗)")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.018, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.0, color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER, rotation=20, ha="right", fontsize=8.4)
    ax.set_ylabel("全天 MAE")
    ax.set_ylim(0, 1.18)
    ax.set_title("(a) 天气变化场景（h=96）", fontsize=10.5, fontweight="bold", color="#1B365D", pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=8.0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Forecast horizon (24h / 48h / 72h) MAE curves
    ax = axes[1]
    hx = [24, 48, 72]
    markers = {"AutoRidge": "o", "Theta": "s", "AutoLGBM": "^", "RidgeNWP": "D", "LGBMNWP": "v"}
    lstyles = {"AutoRidge": "--", "Theta": ":", "AutoLGBM": "-.", "RidgeNWP": "-", "LGBMNWP": "-"}
    for m in MODEL_ORDER:
        ys = [float(h_df[(h_df.horizon_hours == hh) & (h_df.model == m)].mae.iloc[0]) for hh in hx]
        lw = 2.4 if m == "RidgeNWP" else 1.7
        ax.plot(hx, ys, marker=markers[m], linestyle=lstyles[m], linewidth=lw, markersize=5.2,
                color=COLORS[m], label=LABELS[m])
    ax.set_xticks(hx)
    ax.set_xticklabels(["24 h", "48 h", "72 h"], fontsize=8.8)
    ax.set_xlabel("预测时长（整日步长）")
    ax.set_ylabel("全天 MAE")
    ax.set_ylim(0.10, 1.38)
    ax.set_title("(b) 预测时长场景（昼夜占比 ≈ 56.9%）", fontsize=10.5, fontweight="bold", color="#1B365D", pad=10)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=7.0, columnspacing=0.65, handletextpad=0.35)
    ax.annotate("RidgeNWP +6.6%", xy=(72, 0.290), xytext=(51.0, 0.145),
                fontsize=7.4, fontweight="bold", color="#C25134",
                arrowprops=dict(arrowstyle="->", color="#C25134", lw=0.9))
    ax.annotate("AutoRidge ×2.8", xy=(72, 0.979), xytext=(51.0, 1.075),
                fontsize=7.4, fontweight="bold", color="#1D5FA7",
                arrowprops=dict(arrowstyle="->", color="#1D5FA7", lw=0.9))
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (c): 2019-06-07 sudden clear day curve
    ax = axes[2]
    ax2 = ax.twinx()
    t_idx = np.arange(len(c_df))
    ax2.fill_between(t_idx, 0, c_df["nwp_globalirrad"], color="#F4E4C8", alpha=0.65, label="预报辐照 (右轴)")
    ax2.set_ylim(0, 1280)
    ax2.set_ylabel("预报辐照度 (W/m²)", color="#8B6B43", fontsize=8.8)
    ax2.tick_params(axis="y", labelcolor="#8B6B43", labelsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    ax.plot(t_idx, c_df["y"], color="#1E293B", linewidth=2.0, label="实测功率")
    ax.plot(t_idx, c_df["AutoRidge"], color="#1D5FA7", linewidth=1.6, linestyle="--",
            label=f"AutoRidge ({meta['worst_autoridge_window']['mae_AutoRidge']:.3f})", zorder=4)
    ax.plot(t_idx, c_df["RidgeNWP"], color="#C25134", linewidth=1.9,
            label=f"RidgeNWP ({meta['worst_autoridge_window']['mae_RidgeNWP']:.3f})", zorder=5)
    tick_pos = [0, 24, 48, 72, 95]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([c_df["ds"].iloc[i].strftime("%H:%M") for i in tick_pos], fontsize=8.2)
    ax.set_xlabel("2019-06-07 17:45 起（每 15 min 一点）")
    ax.set_ylabel("功率（归一化前原始值）")
    ax.set_ylim(-0.08, 4.95)
    ax.set_title("(c) 骤晴日个例（预报准确捕获跃升）", fontsize=10.5, fontweight="bold", color="#1B365D", pad=10)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper left", frameon=True, facecolor="#FFFFFF",
              edgecolor="#E2E8F0", framealpha=0.92, fontsize=7.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)

    fig.suptitle("第二题：五种预测方法在天气与时长双场景的表现及骤晴日个例",
                 fontsize=12.5, fontweight="bold", color="#0A2F5C", y=0.945)

    png_path = OUT / "fig2_q2_scenarios_and_case.png"
    pdf_path = OUT / "fig2_q2_scenarios_and_case.pdf"
    fig.savefig(png_path, dpi=300, facecolor="#FFFFFF")
    fig.savefig(pdf_path, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
