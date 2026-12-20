"""Render the frozen experiments. No model imports or fits."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image

OUT = Path(__file__).resolve().parent
P = OUT.parent / "q1_q2_pvod"
Q = OUT.parent / "q3_experiments/results"
navy, orange, green, grey = "#1B365D", "#D95F02", "#2E8B57", "#526981"
mpl.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 13,
    "text.color": navy, "axes.labelcolor": navy, "xtick.color": grey, "ytick.color": grey,
    "axes.edgecolor": "#aab8c6", "axes.spines.top": False, "axes.spines.right": False,
    "axes.unicode_minus": False, "pdf.fonttype": 42, "legend.frameon": False})

folds = pd.read_csv(Q/"folds.csv", index_col=0)
public = pd.read_csv(Q/"public_points.csv")
replay = pd.read_csv(Q/"replay_points.csv")
models = ["M0_Ridge", "M1_L1"]

def errors(frame):
    return frame[models].sub(frame.power_mw, axis=0).div(frame.capacity_mw, axis=0)*100

def diagnostics():
    days = pd.read_csv(Q/"paired_days.csv")
    pool = ["M0_Ridge","M1_L1","M1_L2","M2","M4_static_prior"]
    dev = folds.loc[["dev1","dev2","dev3","dev4"], pool]
    loo = [dev.drop(f).mean().idxmin() for f in dev.index]
    wins = days.M1_L1.lt(days.M0_Ridge).groupby(days.fold.str[:3]).sum().to_dict()
    c = public[public.site=="C"]
    signed = errors(c)
    delta = signed.abs().groupby(c.date).mean().eval("M1_L1 - M0_Ridge")
    live = c[c.nwp_ghi>0]
    m4 = days.loc[days.fold=="replay","M4_filter_minus_static_pp"]
    raw = pd.read_csv(P/"outputs/q2/test_comparison_forecasts.csv")
    tree = raw[raw.model=="AutoLGBM"]
    paired = pd.read_csv(P/"tables/q2/paired.csv")
    margins = {}
    for group, z in paired.query("mask=='all' and model=='AutoRidge'").groupby("change"):
        d = z.mae_minus_naive
        leave = (d.sum()-d)/(len(d)-1)
        margins[group] = [int((d<0).sum()), leave.min(), leave.max()]
    info = dict(wins=wins, leave_one_out=loo, C_delta=delta.to_dict(),
        C_mean_pp=delta.mean(), C_contribution_pp=delta.mean()/3,
        C_replay_bias=errors(replay[replay.site=="C"]).M1_L1.mean(),
        C_public_bias=signed.M1_L1.mean(), C_live=len(live),
        C_boundary=int(((live.M1_L1<=0)|(live.M1_L1>=live.capacity_mw)).sum()),
        M4_median=m4.median(), M4_wins=int((m4<0).sum()),
        clipped_mae=(tree.y_pred.clip(lower=0)-tree.y).abs().mean(),
        ridge_wins_and_leave_one_out_range=margins)
    assert wins=={"dev":8,"rep":9,"pub":1} and loo.count("M1_L1")==1
    assert len(live)==156 and info["C_boundary"]==0 and (delta>0).sum()==3
    assert abs(info["clipped_mae"]-.841281)<5e-7
    text=json.dumps(info,indent=2)
    print(text)
    (OUT/"diagnostics.json").write_text(text, encoding="utf8")

def save(fig, name, split=False):
    for ext in ["png","pdf"]:
        fig.savefig(OUT/f"{name}.{ext}", dpi=300, facecolor="white")
    if split:
        with Image.open(OUT/f"{name}.png") as im:
            for i in range(2):
                im.crop((im.width*i//2,0,im.width*(i+1)//2,im.height)).save(
                    OUT/f"{name}_{'ab'[i]}_codex.png",dpi=(300,300))
    plt.close(fig)

def axes_style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dce4eb",lw=.85)
    ax.tick_params(length=0,pad=7)

def curve(fig, rect, data, case):
    ax=fig.add_axes(rect)
    axes_style(ax)
    assert len(data)==96
    is_b=case=="B"
    t=pd.to_datetime(data.time if is_b else data.ds)
    ticks=[0,24,48,72,95]
    ax.set_xticks(ticks,t.dt.strftime("%H:%M").iloc[ticks])
    ax.set_xlim(-1,96)
    ax.set_ylabel("功率（MW）" if is_b else "功率（原始刻度）")
    cols=["power_mw",*models] if is_b else ["y","SeasonalNaive","AutoRidge"]
    if case=="PVOD":
        cols+=["AutoLGBM"]
    lines=[]
    for i,col in enumerate(cols):
        lines.extend(ax.plot(np.arange(96),data[col],color=[navy,green,orange,"#875591"][i],
                     label=col if i else "实测功率",lw=[2.8,2.3,2.3,1.9][i],ls=["-","--","-","-."][i]))
    if case:
        right=ax.twinx()
        right.set_ylabel("辐照度（W/m²）" if is_b else "辐照度（原始刻度）")
        for col,lab,clr,ls in zip(["lmd_ghi","nwp_ghi"] if is_b else ["lmd_totalirrad","nwp_globalirrad"],
                                ["实测辐照","预报辐照"],["#4594bd","#79532e"],[":","--"]):
            lines.extend(right.plot(np.arange(96),data[col],color=clr,label=lab,ls=ls,lw=1.9))
        right.set_ylim(bottom=0)
        right.tick_params(length=0)
    ax.legend(handles=lines,ncol=3,loc="lower center",bbox_to_anchor=(.5,1.015),
              columnspacing=1.0,handlelength=1.85,fontsize=12 if case else 15)
    return ax

def double(title1,title2):
    f=plt.figure(figsize=(16,5.9))
    for x,title in [(.023,title1),(.522,title2)]:
        f.text(x,.927,title,fontsize=16,weight="bold")
    f.add_artist(Line2D([.5,.5],[.055,.965],color="#dce4eb",transform=f.transFigure))
    return f

def pvod():
    f=plt.figure(figsize=(10,5.6))
    a=curve(f,[.093,.16,.865,.69],pd.read_csv(P/"tables/q1/single_window.csv"),None)
    a.set_xlabel("2019-05-13 至 05-14  /  每 15 分钟",labelpad=10)
    save(f,"fig1_q1_window")
    f=double("a   全天误差  /  32 个测试窗","b   06-07 17:45 至 06-08 17:30")
    data=pd.read_csv(P/"tables/q2/change.csv").query("mask=='all'").set_index(["change","model"])
    ax=f.add_axes([.105,.115,.369,.68])
    ticks=np.arange(4)*1.22
    for i,(m,c) in enumerate(zip(["SeasonalNaive","AutoRidge","AutoLGBM"],[green,orange,"#875591"])):
        values=[data.loc[(g,m),v] for g in ["small","large"] for v in ["mae","rmse"]]
        bars=ax.barh(ticks+.28*(i-1),values,height=.24,label=m,color=c)
        ax.bar_label(bars,fmt="%.4f",padding=4,fontsize=11)
    ax.set_yticks(ticks,["小变化 8 窗\nMAE","RMSE","大变化 24 窗\nMAE","RMSE"])
    ax.set_xlim(0,1.82)
    ax.invert_yaxis()
    ax.tick_params(length=0,pad=6)
    ax.axhline(1.83,color="#d4dde8")
    ax.legend(loc="lower center",bbox_to_anchor=(.42,1),fontsize=12,ncol=3,columnspacing=1,handlelength=1)
    curve(f,[.558,.115,.37,.61],pd.read_csv(P/"tables/q2/worst_window.csv"),"PVOD")
    save(f,"fig2_q2_scenarios_and_case",True)

def ladder():
    f=plt.figure(figsize=(16,5.8))
    labels=["SeasonalNaive","M0_Ridge","M1_L2","M1_L1","M2","M3","M4 静态先验","M4 前向滤波"]
    for j,(col,title) in enumerate(zip(["dev_mean","replay","public"],
                                      ["开发期  /  四折均值","模拟回放  /  96 天","锁模后  /  12 月公开"])):
        ax=f.add_axes([.16+.282*j,.095,.247,.785])
        values=folds.loc[col]
        colors=[orange if m=="M1_L1" else green if m=="M3" else "#96adc3" for m in values.index]
        ax.barh(np.arange(8),values,color=colors,height=.61)
        for i,v in enumerate(values):
            ax.text(v+.09,i,f"{v:.4f}",va="center",fontsize=14,weight="bold" if v==values.min() else "normal")
        ax.set(ylim=(7.6,-.6),xlim=(0,6.75))
        ax.set_yticks(range(8),labels if not j else [""]*8,fontsize=15)
        ax.tick_params(length=0,pad=12)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title,fontsize=16,weight="bold",loc="left",pad=10)
    f.add_artist(Line2D([.704,.704],[.086,.974],ls="--",lw=1.8,color=grey,transform=f.transFigure))
    f.text(.023,.90,"nMAE（%）",size=16,weight="bold")
    f.text(.16,.02,"橙色  M1_L1：按预注册规则入选",color=orange,size=14)
    f.text(.54,.02,"绿色  M3：回放与公开段均最低",color=green,size=14)
    save(f,"fig3_q3_ablation_ladder")

def ladder_v3():
    """Render the v2-to-v3 comparison from the locked, post-bugfix records."""
    v3 = json.loads((OUT.parent/"q3_boost/v3_summary.json").read_text(encoding="utf-8"))
    a = v3["table_A"]["scores"]
    b1 = v3["table_B"]["B1_12d"]
    b2 = v3["table_B"]["B2_all89"]
    # Keep one shared row order across all panels.  The old version mixed
    # unrelated public/v2 values into panel A and used shorter lists in B1/B2,
    # which shifted labels after invert_yaxis().
    labels = ["M1_L1", "M3_old", "C1", "C2", "C3", "C4", "C5", "C6"]
    panels = [
        ("v2 消融 / v3 表 A（1–11 月）", {
            "M1_L1": a["M1_L1"], "M3_old": a["M3_old"],
            "C1": a["C1"], "C2": a["C2"],
            "C3": a["C3"], "C4": a["C4"], "C5": a["C5"], "C6": a["C6"]}),
        ("F5 B1 / 12 日冻结回放", {k: b1[k] for k in labels}),
        ("F5 B2 / 89 日冻结长窗", {k: b2[k] for k in labels}),
    ]
    f = plt.figure(figsize=(16, 5.8))
    for j, (title, values) in enumerate(panels):
        ax = f.add_axes([.08 + .31*j, .16, .27, .70])
        names = labels
        vals = [values[k] for k in names]
        colors = [orange if k == "C6" else green if k == "M3_old" else "#96adc3" for k in names]
        bars = ax.barh(np.arange(len(names)), vals, color=colors, height=.62)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=10)
        ax.set_yticks(np.arange(len(names)), names if j == 0 else [""] * len(names))
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals) + .35)
        ax.set_xticks([])
        ax.tick_params(length=0, pad=7)
        ax.set_title(title, fontsize=15, weight="bold", loc="left", pad=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
    f.text(.08, .94, "Q3：修复已过审契约后的首次有效实现；C6 = 0.5 × C2 + 0.5 × C5",
           size=16, weight="bold", color=navy)
    f.text(.08, .04, "C1–C6 为预注册候选；1–11 月未覆盖冬季，12 月公开段仅作锁模后复核，不参与改选。",
           size=12, color=grey)
    save(f, "fig3_q3_ablation_ladder")

def bias():
    f=double("a   B 站  /  2025-10-04","b   12 月公开复核  /  含夜间")
    curve(f,[.062,.12,.367,.605],pd.read_csv(Q/"worst_replay.csv"),"B")
    e=errors(public)
    for i,frame in enumerate([e.abs(),e]):
        ax=f.add_axes([.59,.535-.411*i,.38,.25])
        z=frame.groupby(public.site).mean()
        for k,c in enumerate([green,orange]):
            bars=ax.barh(np.arange(3)+(k-.5)*.35,z.iloc[:,k],height=.31,color=c,label=models[k])
            ax.bar_label(bars,fmt="%.3f",padding=4,fontsize=12)
        ax.axvline(0,lw=.8,color=grey)
        ax.set_yticks(range(3),z.index)
        ax.set_xlim(*[(-.05,z.max().max()+.88),(min(-.9,z.min().min()-.95),z.max().max()+1)][i])
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.tick_params(length=0,pad=10)
        ax.set_title(["nMAE（%）","平均偏差（%）  /  正值表示高估"][i],loc="left",fontsize=14,pad=10)
        for s in ax.spines.values():
            s.set_visible(False)
        if not i:
            ax.legend(ncol=2,loc="lower right",bbox_to_anchor=(1.02,1),fontsize=12,columnspacing=1,handlelength=1)
    save(f,"fig4_q3_diagnostics_and_case",True)


def ladder_p3():
    """Render the v2 -> v3 -> v4.1 comparison from the locked P3 records."""
    summary = json.loads((OUT.parent/"q3_v4_1/v41_summary.json").read_text(encoding="utf-8"))
    panels = [
        ("表 A / 1–11 月 175 日", summary["table_A"]["scores"]),
        ("B1 / F5 冻结 12 日", summary["table_B"]["B1_12d"]["scores"]),
        ("B2 / F5 冻结 89 日", summary["table_B"]["B2_all89"]["scores"]),
    ]
    names = ["M1_L1", "C6", "T0_Alone", "L0_Alone", "P1", "P2", "P3"]
    v3 = json.loads((OUT.parent/"q3_boost/v3_summary.json").read_text(encoding="utf-8"))
    values = {
        "M1_L1": [v3["table_A"]["scores"]["M1_L1"],
                   v3["table_B"]["B1_12d"]["M1_L1"],
                   v3["table_B"]["B2_all89"]["M1_L1"]],
        "C6": [summary["table_A"]["scores"]["C6"],
               summary["table_B"]["B1_12d"]["scores"]["C6"],
               summary["table_B"]["B2_all89"]["scores"]["C6"]],
        "T0_Alone": [summary["table_A"]["scores"]["T0_Alone"],
                     summary["table_B"]["B1_12d"]["scores"]["T0_Alone"],
                     summary["table_B"]["B2_all89"]["scores"]["T0_Alone"]],
        "L0_Alone": [summary["table_A"]["scores"]["L0_Alone"],
                     summary["table_B"]["B1_12d"]["scores"]["L0_Alone"],
                     summary["table_B"]["B2_all89"]["scores"]["L0_Alone"]],
        "P1": [summary["table_A"]["scores"]["P1"],
               summary["table_B"]["B1_12d"]["scores"]["P1"],
               summary["table_B"]["B2_all89"]["scores"]["P1"]],
        "P2": [summary["table_A"]["scores"]["P2"],
               summary["table_B"]["B1_12d"]["scores"]["P2"],
               summary["table_B"]["B2_all89"]["scores"]["P2"]],
        "P3": [summary["table_A"]["scores"]["P3"],
               summary["table_B"]["B1_12d"]["scores"]["P3"],
               summary["table_B"]["B2_all89"]["scores"]["P3"]],
    }
    f = plt.figure(figsize=(16, 5.8))
    for j, (title, _) in enumerate(panels):
        ax = f.add_axes([.08 + .31*j, .16, .27, .70])
        vals = [values[k][j] for k in names]
        colors = [orange if k == "P3" else green if k in {"P1", "P2"} else "#96adc3"
                  for k in names]
        bars = ax.barh(np.arange(len(names)), vals, color=colors, height=.62)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=10)
        ax.set_yticks(np.arange(len(names)), names if j == 0 else [""]*len(names))
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals) + .35)
        ax.set_xticks([])
        ax.tick_params(length=0, pad=7)
        ax.set_title(title, fontsize=15, weight="bold", loc="left", pad=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
    f.text(.08, .94, "Q3：v2 → v3 C6 → v4 HMM/X5 熔断 → v4.1 P3",
           size=16, weight="bold", color=navy)
    f.text(.08, .04, "P3 = (G0 + T0 + L0) / 3；G0 为 k_day 条件中位数物理映射；12 月仅作工程终检。",
           size=12, color=grey)
    save(f, "fig3_q3_ablation_ladder")


def bias_p3():
    """Render station-level P3 engineering comparison without December data imports."""
    f = double("a   B 站高误差日 / 旧回放锚点", "b   12 月工程终检 / P3 与基线")
    curve(f, [.062, .12, .367, .605], pd.read_csv(Q/"worst_replay.csv"), "B")
    old = public.groupby("site")[["M0_Ridge", "M1_L1"]].apply(
        lambda x: errors(public.loc[x.index]).abs().mean())
    p3 = np.array([1.6663615700, 1.7003927298, 2.0748261962])
    ax = f.add_axes([.59, .535, .38, .25])
    z = np.column_stack([old["M0_Ridge"].to_numpy(), old["M1_L1"].to_numpy(), p3])
    for k, (name, color) in enumerate(zip(["M0_Ridge", "M1_L1", "P3"], [green, orange, navy])):
        bars = ax.barh(np.arange(3)+(k-1)*.26, z[:, k], height=.23, color=color, label=name)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=11)
    ax.set_yticks(range(3), ["A", "B", "C"])
    ax.set_xlim(-.05, z.max()+.88)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.tick_params(length=0, pad=10)
    ax.set_title("nMAE（%） / 含夜间", loc="left", fontsize=14, pad=10)
    ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1.02, 1),
              fontsize=10, columnspacing=.8, handlelength=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax = f.add_axes([.59, .124, .38, .25])
    z = public.groupby("site")[["M0_Ridge", "M1_L1"]].mean()
    for k, color in enumerate([green, orange]):
        bars = ax.barh(np.arange(3)+(k-.5)*.35, z.iloc[:, k], height=.31,
                       color=color, label=z.columns[k])
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=12)
    ax.axvline(0, lw=.8, color=grey)
    ax.set_yticks(range(3), ["A", "B", "C"])
    ax.set_xlim(min(-.9, z.min().min()-.95), z.max().max()+1)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.tick_params(length=0, pad=10)
    ax.set_title("旧基线有符号偏差（%） / 正值表示高估", loc="left", fontsize=14, pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(f, "fig4_q3_diagnostics_and_case", True)

def bias():
    """Use the locked C6 public score in the Q3 comparison panel."""
    f=double("a   B 站 /  2025-10-04（旧定稿回放审计）","b   12 月公开复核 / C6 与旧基线")
    curve(f,[.062,.12,.367,.605],pd.read_csv(Q/"worst_replay.csv"),"B")
    e=errors(public)
    old_abs=e.abs().groupby(public.site).mean()
    c6=np.array([1.7239411202,1.4586779720,2.1148241951])
    ax=f.add_axes([.59,.535,.38,.25])
    z=np.column_stack([old_abs["M0_Ridge"].to_numpy(), old_abs["M1_L1"].to_numpy(), c6])
    for k,(name,c) in enumerate(zip(["M0_Ridge","M1_L1","C6"],[green,orange,navy])):
        bars=ax.barh(np.arange(3)+(k-1)*.26,z[:,k],height=.23,color=c,label=name)
        ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=11)
    ax.set_yticks(range(3),["A","B","C"])
    ax.set_xlim(-.05,z.max()+.88)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.tick_params(length=0,pad=10)
    ax.set_title("nMAE（%） / 含夜间",loc="left",fontsize=14,pad=10)
    ax.legend(ncol=3,loc="lower right",bbox_to_anchor=(1.02,1),fontsize=10,columnspacing=.8,handlelength=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax=f.add_axes([.59,.124,.38,.25])
    z=e.groupby(public.site).mean()
    for k,c in enumerate([green,orange]):
        bars=ax.barh(np.arange(3)+(k-.5)*.35,z.iloc[:,k],height=.31,color=c,label=models[k])
        ax.bar_label(bars,fmt="%.3f",padding=4,fontsize=12)
    ax.axvline(0,lw=.8,color=grey)
    ax.set_yticks(range(3),["A","B","C"])
    ax.set_xlim(min(-.9,z.min().min()-.95),z.max().max()+1)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.tick_params(length=0,pad=10)
    ax.set_title("旧基线平均偏差（%） / 正值表示高估",loc="left",fontsize=14,pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(f,"fig4_q3_diagnostics_and_case",True)

if __name__=="__main__":
    diagnostics()
    pvod()
    ladder_p3()
    bias_p3()
