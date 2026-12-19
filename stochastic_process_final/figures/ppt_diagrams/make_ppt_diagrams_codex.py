"""Draw P03/P04/P09 from the archived runs, without importing or fitting a model."""
from pathlib import Path
import json
import warnings

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
P = ROOT / "q1_q2_pvod"
Q = ROOT / "q3_experiments/results"
W, H = 864, 374.4  # Layout units are physical points.
N, O, G, V, S = "#1B365D", "#D95F02", "#2E8B57", "#5C6BC0", "#4A5568"
ICE, WARM, MINT, LINE = "#F4F7FA", "#FFF7F0", "#EEF6F1", "#CFDBE6"
WHITE = "#FFFFFF"
mpl.rcParams.update({"font.family": ["Arial", "Microsoft YaHei"], "pdf.fonttype": 42,
                     "mathtext.fontset": "dejavusans", "path.simplify": False,
                     "axes.unicode_minus": False, "savefig.facecolor": WHITE})
warnings.filterwarnings("error", message="Glyph .* missing from .*font.*")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def data():
    station = Path("packages/energy-expert/dataset/PVOD/station00.csv")
    raw = pd.read_csv(next(p for p in [P/"Wanxiang"/station, ROOT.parent/station] if p.exists()),
                      parse_dates=["date_time"])
    assert raw.shape == (28896, 15)
    assert [sum(raw.columns.str.startswith(k)) for k in ("nwp_", "lmd_")] == [7, 6]
    step = pd.Timedelta("15min")
    # Same order as the Route B load_station implementation: remove duplicates first.
    df = raw.sort_values("date_time").drop_duplicates("date_time").set_index("date_time")
    gaps = df.index[df.index.to_series().diff() > step]
    df = df.loc[gaps[-1]:]
    assert len(df) == 15802 and df.index.equals(pd.date_range(df.index[0], periods=len(df), freq=step))
    split = [int(len(df)*.6), int(len(df)*.2)]
    split.append(len(df)-sum(split))
    assert split == [9481, 3160, 3161]
    peak = df.power.iloc[:split[0]].max()
    assert np.isclose(peak, 5.125781)
    win = pd.read_csv(P/"tables/q1/single_window.csv", parse_dates=["ds", "origin"])
    t = win.ds.iloc[0]
    assert t == pd.Timestamp("2019-05-13 17:45") and win.origin.eq(t-step).all()
    assert list(win.ds) == list(pd.date_range(t, periods=96, freq=step))
    hist = df.loc[t-672*step:t-step, "power"]
    assert len(hist) == 672
    np.testing.assert_allclose(df.loc[win.ds, "power"], win.y)
    np.testing.assert_allclose(hist.iloc[-96:], win.SeasonalNaive, atol=1e-12)
    sel = read(P/"tables/q2/selection.json")
    assert sel["inner_n_windows"] == 91
    logs = sel["tuning_logs"]
    for name in ("AutoRidge", "AutoLGBM"):
        assert logs[name][0]["num_samples"] == 3
        assert logs[name][0]["best_config"]["mlf_init_params"]["lags"] == [96]
    trees = logs["AutoLGBM"][0]["best_config"]["model_params"]
    assert (trees["n_estimators"], trees["num_leaves"]) == (80, 2)
    scores = pd.read_csv(P/"tables/q2/ranking.csv").set_index("model")
    assert scores.mae_val.idxmin() == scores.mae_test.idxmin() == "AutoRidge"
    groups = pd.read_csv(P/"tables/q2/windows.csv").change.value_counts()
    assert groups.to_dict() == {"large": 24, "small": 8}
    neg = pd.read_csv(P/"tables/q2/power_check.csv", index_col=0).at["AutoLGBM","below_minus_1e_8"]

    train = pd.read_csv(ROOT/"Wanxiang_PV_Student/train.csv", parse_dates=["time"])
    assert list(train) == "site time capacity_mw nwp_ghi nwp_temp lmd_ghi lmd_temp power_mw".split()
    assert train.groupby("site").capacity_mw.unique().map(list).to_dict() == {"A":[8],"B":[15],"C":[25]}
    zeros = train.loc[train.time < "2025-11-30", "lmd_ghi"].eq(0).sum()
    assert zeros == 47158
    public = pd.read_csv(Q/"public_points.csv", parse_dates=["time"])
    # The first public example is A01 in the unmodified course driver.
    block = train.loc[(train.site == "A") & (train.time >= "2025-11-30")].iloc[:768]
    assert list(block.time) == list(pd.date_range("2025-11-30", periods=768, freq=step))
    h, f = block.iloc[:672], block.iloc[672:, :5]
    day = public.loc[(public.site == "A") & (public.date == "2025-12-07")]
    pd.testing.assert_frame_equal(block.iloc[672:].reset_index(drop=True),
                                  day[list(train)].reset_index(drop=True))
    assert day.M1_L1.shape == (96,) and np.isfinite(day.M1_L1).all()
    lock, decision = read(Q/"lock.json"), read(Q/"decision.json")
    scores3 = pd.read_csv(Q/"folds.csv", index_col="fold")
    winner = decision["winner"]
    assert lock["k"] == 4 and lock["tree"]["loss"] == "absolute_error"
    assert winner == lock["best_F"] == "M1_L1"
    assert decision["gates"]["M4_hmm_filter"]["M4_static_prior"]["passed"]
    assert not any(decision["gates"][k][winner]["passed"] for k in ("M3","M4_hmm_filter"))
    print("PVOD", hist.index[[0,-1]], win.ds.iloc[[0,-1]].tolist(), "A01", h.shape, f.shape)
    return dict(raw=raw.shape, df=df, split=split, peak=peak, hist=hist, win=win, h=h, f=f,
                day=day, scores=scores, neg=neg, groups=groups, zeros=zeros, scores3=scores3,
                gates=decision["gates"], winner=winner)


class Sheet:
    def __init__(self):
        self.fig = plt.figure(figsize=(12, 5.2), dpi=300)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
        self.ax.axis("off")
        self.labels = []

    def text(self, x, y, s, size=11, color=N, bold=False, align="left", width=None):
        obj = self.ax.text(x, y, s, fontsize=size, color=color, ha=align, va="center",
                           weight="bold" if bold else "normal", zorder=6)
        self.labels.append((obj, width))

    def mid(self, x, y, s, size=11, color=N, bold=False, width=None):
        self.text(x, y, s, size, color, bold, "center", width)

    def box(self, x, y, w, h, fill=ICE, radius=5, edge="none"):
        self.ax.add_patch(FancyBboxPatch((x,y), w,h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                        fc=fill, ec=edge, lw=.9, zorder=1))

    def line(self, x, y, u, v, color=LINE, width=1, style="-"):
        self.ax.plot([x,u],[y,v], color=color, lw=width, ls=style, solid_capstyle="round", zorder=2)

    def arrow(self, x, y, u, v, color=N, lw=1.6):
        self.ax.add_patch(FancyArrowPatch((x,y),(u,v), arrowstyle="-|>", color=color,
                                          shrinkA=0, shrinkB=0, lw=lw, mutation_scale=10, zorder=3))

    def dot(self, x, y, r, c):
        self.ax.add_patch(Circle((x,y),r,fc=c,ec="none",zorder=4))

    def heading(self, x, y, w, title, color=N):
        self.line(x,y+14,x+w,y+14,color,1.5)
        self.text(x,y,title,14,color,True,width=w)

    def plot(self, x, y, w, h, ys, colors, ymax, ticks=(), top=None, divisions=0):
        a = self.fig.add_axes([x/W,1-(y+h)/H,w/W,h/H], facecolor="none")
        a.set_axis_off()
        n = len(ys[0])
        a.set(xlim=(0,n-1), ylim=(-.035*ymax,ymax))
        a.axhline(0, color="#A8BACB", lw=.85)
        if top:
            a.axhline(ymax, color=LINE, lw=1.1)
            self.text(x-6,y,top,10,S,align="right")
            self.text(x-6,y+h-2,"0",10,S,align="right")
        if divisions:
            for pos in range(96,n,96):
                a.axvline(pos, color=LINE, lw=.7)
        for pos, label in ticks:
            a.axvline(pos, color=LINE, lw=.7)
            self.text(x+w*pos/(n-1),y+h+10,label,10,S,
                      align="left" if pos==0 else "right" if pos==n-1 else "center")
        for j,(series,c) in enumerate(zip(ys,colors)):
            arr = np.asarray(series)
            assert len(arr)==n and np.isfinite(arr).all() and arr.min()>=-.03*ymax and arr.max()<=ymax
            if len(ys)==1:
                a.fill_between(np.arange(n),arr,0,color=c,alpha=.10)
            a.plot(arr,color=c,lw=1.25 if n>96 else 1.8,ls=(0,(4,2)) if j else "-")

    def save(self, name):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        bounds = []
        for obj, limit in self.labels:
            b = obj.get_window_extent(renderer).transformed(self.ax.transData.inverted())
            x0,x1,y0,y1 = b.xmin,b.xmax,b.ymin,b.ymax
            assert x0>0 and x1<W and y0>0 and y1<H, obj.get_text()
            assert not limit or x1-x0 <= limit, (obj.get_text(),round(x1-x0,1),limit)
            for l,r,t,bottom,other in bounds:
                assert min(x1,r)-max(x0,l)<.1 or min(y1,bottom)-max(y0,t)<.1, (obj.get_text(),other)
            bounds.append((x0,x1,y0,y1,obj.get_text()))
        path = OUT / f"fig_ppt_{name}_codex"
        for ext in ("png","pdf"):
            self.fig.savefig(path.with_suffix("."+ext), dpi=300)
        with Image.open(path.with_suffix(".png")) as img:
            assert img.size == (3600,1560) and all(abs(v-300)<.1 for v in img.info["dpi"])
        print(name, len(bounds), "text boxes checked")
        plt.close(self.fig)


def task_io(d):
    a = Sheet()
    a.heading(8,18,342,"Q1 / Q2    输入  ·  PVOD station00")
    a.heading(375,18,182,"路线 B  ·  滚动推理")
    a.heading(582,18,274,"输出  ·  未来 96 步功率")
    a.text(9,49,"过去 672 步历史功率",12,N,True)
    a.text(138,49,r"$y_{t-671:t}$",12,N)
    a.text(348,49,"每 15 分钟 1 点",11,S,align="right")
    a.plot(26,69,321,58,[d["hist"]],[N],6,[(0,"2019-05-06 17:45"),(671,"05-13 17:30")],"6",7)
    a.box(8,153,342,25,WARM)
    a.mid(179,165,"不使用 7 列预报气象和 6 列实测气象",11.5,O,True)
    for yy in (104,286):
        for xx in (353,560):
            a.arrow(xx,yy,xx+19,yy,N if yy==104 else G)
    a.box(375,43,182,135,ICE)
    a.mid(466,62,"能量专家  ·  纯功率外推",12,N,True)
    a.mid(466,85,"h = 96     step = 96",12,N,True)
    for i in range(3):
        for j in range(8):
            a.box(391+15*(j+i),102+10*i,13,7,O if j==7 else "#8EA8C4",1)
    a.mid(466,153,"每次向前滚动 24 小时",11.5,S)
    a.line(8,189,856,189,LINE,1.2)
    a.heading(8,208,342,"Q3    输入  ·  学生包 A 站",G)
    a.heading(375,208,182,"预测日  ·  单次调用",G)
    a.heading(582,208,274,"输出  ·  (96,) 有限 MW 数组",G)
    a.line(190,234,190,305,LINE)
    for x,name in [(8,"history  (672 × 8)"),(201,"forecast  (96 × 5)")]:
        a.text(x,240,name,13,G,True)
    a.text(8,259,"11/30 至 12/06 功率 (MW)",10.5,S)
    a.text(201,259,"12/07 预报辐照 (W/m²)",10.5,S)
    a.plot(22,273,158,32,[d["h"].power_mw],[N],5,top="5",divisions=7)
    a.plot(227,273,121,32,[d["f"].nwp_ghi],[G],400,top="400")
    a.text(8,320,"共有字段：site, time, capacity_mw, nwp_ghi, nwp_temp",10.5,N,width=342)
    a.text(8,340,"历史另含：lmd_ghi, lmd_temp, power_mw",10.5,N)
    a.text(8,359,"次日预报不含 lmd_* 和 power_mw",11,O,True)
    a.box(375,233,182,133,MINT)
    a.mid(466,250,"00:00  一次预测全天",12,G,True)
    a.mid(466,272,"predict(models, history,",11.5,N,True)
    a.mid(466,289,"forecast)",11.5,N,True)
    a.line(388,304,544,304,"#B4D6C2")
    a.mid(466,322,"无状态，不读当日实测",11,S)
    a.mid(466,349,"定稿仅使用 forecast",11.5,G,True)
    for j,(df,truth,model) in enumerate([(d["win"],"y","AutoRidge"),(d["day"],"power_mw","M1_L1")]):
        offset = 190*j
        a.line(585,49+offset,604,49+offset,N,2)
        a.text(610,49+offset,"实测",11,N)
        a.line(645,49+offset,667,49+offset,O,2,"--")
        a.text(672,49+offset,model,11,O,True)
        a.text(854,49+offset,"2025-12-07" if j else r"$\hat y_{t+1:t+96}$",11,S,align="right")
        ticks = [(0,"00:00"),(48,"12:00"),(95,"23:45")] if j else [(0,"05/13 17:45"),(48,"05:45"),(95,"05/14 17:30")]
        a.plot(600,69+offset,253,58,[df[truth],df[model]],[N,O],5 if j else 6,ticks,"5" if j else "6")
    a.text(583,161,"MAE / RMSE  ·  未提供装机容量",11.5,N,True)
    a.text(583,177,f"相对误差分母：训练峰值 {d['peak']:.6f}",10.5,S)
    a.text(583,347,"容量归一 nMAE  ·  含夜间，三站等权",11,N,True)
    a.text(583,363,"A / B / C 站装机容量：8 / 15 / 25 MW",10.5,S)
    a.save("task_io")


def route_b(d):
    a = Sheet()
    for x,w,title in [(8,204,"01    清洗与时序切分"),(244,361,"02    纯历史功率模型"),
                      (639,217,"03    滚动选模与测试")]:
        a.heading(x,18,w,title)
    a.arrow(215,18,237,18)
    a.arrow(610,18,632,18)
    a.box(8,45,204,52,ICE)
    a.mid(110,62,"station00.csv",14,N,True)
    a.mid(110,83,f"{d['raw'][0]:,} × {d['raw'][1]}   ·   15 分钟采样",11,S)
    a.arrow(110,101,110,116)
    a.mid(110,131,"按时间排序、去重",12,N,True)
    a.mid(110,152,"取最后缺口之后，不插值",11,S)
    a.mid(110,180,f"{len(d['df']):,} 个连续点",15,G,True)
    a.mid(110,202,d["df"].index[0].strftime("%Y-%m-%d  %H:%M"),11.5,S)
    a.mid(110,220,d["df"].index[-1].strftime("至  %Y-%m-%d  %H:%M"),11.5,S)
    x = 8
    for j,(name,c,n) in enumerate(zip(("训练","验证","测试"),(N,V,G),d["split"])):
        w = 204*n/len(d["df"])
        a.ax.add_patch(Rectangle((x,243),w,23,fc=c,ec=WHITE,lw=.8))
        a.mid(x+w/2,254,f"{w/204:.0%}",11,WHITE,True)
        x += w
        y = 287+29*j
        a.dot(16,y,4,c)
        a.text(29,y,name,11.5,c,True)
        a.text(123,y,f"{n:,} 点",11.5,N,align="right")
        a.text(205,y,"内层 91 窗" if not j else f"{n//96} 完整窗",11,S,align="right")

    a.box(244,45,361,35,N)
    a.mid(424.5,62,"共用 672 步历史功率   ·   每窗预测 96 步",13,WHITE,True)
    a.line(232,62,244,62,N,1.3)
    a.line(232,62,232,322,N,1.3)
    for y,c,fill,title,tag,desc,note in [
        (93,G,MINT,"SeasonalNaive","持续性基准","重放最近 96 步的功率","预测值等于前一天同刻实测值"),
        (187,O,WARM,"AutoRidge","验证与测试 MAE 最低","滞后特征线性加权，L2 正则","搜索滞后组合，本次选中 96 步"),
        (281,V,"#F2F3FC","AutoLGBM","梯度提升树","滞后 96 步，80 棵两叶树逐轮累加",
         f"本次未裁剪，{d['neg']:,} 个负值点（< −1e-8）")]:
        a.arrow(232,y+41,249,y+41,N,1.3)
        a.box(252,y,353,83,fill)
        a.line(351,y+12,351,y+71,"#CFD9E4",1)
        a.text(363,y+17,title,13.5,c,True)
        a.text(596,y+17,tag,10.5,c,True,"right")
        a.text(363,y+42,desc,11.5,N)
        a.text(363,y+64,note,10.8,S)
    a.plot(259,109,34,31,[d["hist"].iloc[-96:]],[N],5)
    a.arrow(296,127,307,127,G,1.2)
    a.plot(310,109,34,31,[d["win"].SeasonalNaive],[G],5)
    a.mid(276,156,"昨日",10.5,N)
    a.mid(327,156,"今日",10.5,G)
    for i in range(3):
        yy=202+16*i
        a.line(274,yy,307,218,O,1.15)
        a.dot(274,yy,4,N)
    a.arrow(315,218,338,218,O)
    a.dot(307,218,9,O)
    a.mid(307,218,"Σ",11,WHITE,True)
    a.mid(302,252,"线性加权",10.5,O,True)
    for xx in (271,302,333):
        for j in (-1,1):
            a.line(xx,301,xx+j*8,319,V,1.3)
            a.dot(xx+j*8,319,3.5,V)
        a.dot(xx,301,4,N)
    for xx in (286.5,317.5):
        a.mid(xx,309,"+",11,V,True)
    a.mid(302,346,"逐轮纠偏",10.5,V,True)

    a.line(620,135,620,322,N,1.3)
    for yy in (135,228,322):
        a.line(606,yy,620,yy,N,1.3)
    a.line(620,135,620,59,N,1.3)
    a.arrow(620,59,637,59,N,1.3)
    a.line(649,59,649,311,LINE,2)
    for j,(title,detail,detail2) in enumerate([
        ("训练段内搜索并拟合","两种 Auto 模型各试 3 组","内层滚动 91 窗"),
        ("验证 32 窗，按 MAE 升序","AutoRidge 排名第一",f"验证 MAE  {d['scores'].at['AutoRidge','mae_val']:.6f}"),
        ("固定配置，重新拟合","合并训练段与验证段","Q1 取前 2 名，Q2 取前 3 名"),
        ("测试 32 窗，冻结权重","每 96 步更新可见历史",f"AutoRidge MAE  {d['scores'].at['AutoRidge','mae_test']:.6f}"),
        ("同窗对比 MAE / RMSE","按预报辐照变化事后分组",
         f"小变化 {d['groups'].small} 窗   /   大变化 {d['groups'].large} 窗")]):
        y = 59+63*j
        color = O if j==1 else G if j==4 else N
        a.dot(649,y,9,color)
        a.mid(649,y,str(j+1),10.5,WHITE,True)
        a.text(666,y,title,12,color,True,width=190)
        a.text(666,y+19,detail,11,S,width=190)
        a.text(666,y+36,detail2,11,S,width=190)
    a.save("q12_pipeline")


def ablation(d):
    a = Sheet()
    a.heading(8,18,148,"01    两类输入")
    a.heading(185,18,456,"02    分站建模与同架构对照")
    a.heading(669,18,187,"03    预注册选模")
    a.box(8,44,148,146,ICE)
    a.text(18,60,"F   次日预报",13,N,True)
    a.text(18,81,"forecast  (96 × 5)",12,N,True)
    a.line(18,94,146,94)
    for i,txt in enumerate(["g = nwp_ghi / 1000","温度 nwp_temp / 30","日内、年内正余弦","全天形态与邻点滑窗"]):
        a.text(18,109+20*i,txt,11,S)
    a.box(8,217,148,147,MINT)
    a.text(18,235,"H   历史观测",13,G,True)
    a.text(18,256,"history  (672 × 8)",12,G,True)
    a.line(18,270,146,270,"#B4D6C2")
    for i,txt in enumerate(["仅用此前连续 7 天","功率、预报与实测气象","逐窗重置滤波先验","禁用目标日实测"]):
        a.text(18,285+20*i,txt,11,S)

    # Separate input rails: the static M4 comparator receives F, never H at inference.
    a.line(156,66,169,66,N,1.3)
    a.line(169,66,169,307,N,1.3)
    for y in [66,119,169,219,307]:
        a.arrow(169,y,183,y,N,1.2)
    a.line(156,288,161,288,G,1.4)
    a.line(161,235,161,343,G,1.4)
    for y in [235,343]:
        a.line(161,y,177,y,WHITE,4)
        a.arrow(161,y,183,y,G,1.25)
    a.box(185,44,456,37,ICE)
    a.text(196,62,"M0_Ridge",13,N,True)
    a.text(285,62,"只用 g，无截距岭回归",11,N)
    a.text(630,62,f"原版公开 {d['scores3'].at['public','M0_Ridge']:.4f}%",11,S,align="right")
    a.box(185,86,456,57,ICE)
    a.box(390,89,248,51,WARM,4)
    a.text(196,102,"M1_L2",13,N,True)
    a.text(252,102,"Ridge  α = 1.0",11,N)
    a.text(196,126,"同一组 12 维 F，正则强度不同",10.5,S,width=190)
    a.text(400,102,"M1_L1",13,O,True)
    a.text(456,102,"QuantileRegressor  α = 0",11,O,True)
    a.text(400,126,"分站中位数回归，裁剪至 [0, capacity_mw]",10.5,N,width=232)
    a.box(185,148,456,39,ICE)
    a.text(196,167,"M2",13,N,True)
    a.text(232,167,"18 维 F",11,N,True)
    a.text(288,167,"HistGradientBoosting  ·  absolute_error",11,N)
    a.text(630,167,"拟合残差",10.5,S,align="right")
    a.line(186,195,640,195,LINE,1,"--")
    a.box(185,203,456,56,MINT)
    a.text(196,218,"M3",13,G,True)
    a.text(232,218,"M2 + 10 维 H",11.5,G,True)
    a.text(630,218,"同样本、同树参数、同裁剪",11,G,True,"right")
    a.text(196,236,"昨日同刻功率、7 日同刻均值与波动、有效日照段效率比等",10.7,N)
    a.text(196,251,f"日照段先求和再相除，避开公开训练段 {d['zeros']:,} 个零辐照点",10.5,S)
    a.box(185,264,456,100,"#F2F3FC")
    a.text(196,279,"M4   按日 GMM-HMM",13,V,True)
    a.text(630,279,"4 个状态，每状态 2 个对角高斯分量",10.5,V,True,"right")
    a.text(196,297,"训练折全局 EM 估参；共享发射模型，各自训练预测头",10.8,N)
    a.text(196,315,"M4_static_prior",11,V,True)
    a.text(298,315,"固定先验",11,N)
    a.text(196,342,"M4_hmm_filter",11,G,True)
    a.text(298,335,"7 日前向滤波与转移",10.5,N)
    a.text(298,351,r"$P(S_{t-1}|H)\rightarrow P(S_t|H)$",10.5,N)
    a.line(405,315,419,315,V)
    a.line(405,343,419,343,G)
    a.line(419,315,419,343,V)
    a.arrow(419,329,439,329,V,1.3)
    a.box(445,307,185,49,WHITE,4)
    a.mid(537,321,"当日 F 边缘似然更新",11,V,True)
    a.mid(537,341,r"$\gamma_t \propto p(F_t\mid S_t)\,\pi_t$",11,N)

    a.line(653,62,653,316,LINE,1.6)
    for y in (62,115,167,231,316):
        a.line(641,y,653,y,LINE,1.6)
        a.dot(653,y,2.6,N)
    a.arrow(653,167,667,167,N,1.4)
    a.box(669,44,187,64,ICE)
    a.mid(762.5,60,"4 × 32 天扩窗开发",13,N,True)
    a.mid(762.5,80,"无历史池取平均 nMAE 最低者",10.5,S,width=181)
    a.mid(762.5,97,f"基准  {d['winner']}",11.5,O,True)
    a.mid(762.5,126,"历史模型须同时满足",12,N,True)
    for j,txt in enumerate(["开发均值更低，至少胜 3/4 折","96 天冻结回放仍改善","M4 还须胜过静态先验"]):
        a.mid(762.5,146+j*18,txt,11,S,width=186)
    a.line(680,196,845,196,LINE)
    m3=d["gates"]["M3"][d["winner"]]
    m4=d["gates"]["M4_hmm_filter"][d["winner"]]
    a.mid(762.5,211,f"M3 开发仅胜 {m3['wins']}/4 折",11,N,True)
    a.mid(762.5,229,f"M4 滤波回放 {m4['replay_delta_pp']:+.4f} pp",11,N,True)
    a.arrow(762.5,242,762.5,254,O)
    a.box(669,260,187,54,WARM)
    a.mid(762.5,276,f"锁定  {d['winner']}",14,O,True)
    a.mid(762.5,298,"Wanxiang_PV_Student/solution.py",10,N,width=182)
    a.line(671,322,854,322,S,1,"--")
    a.mid(762.5,337,f"12 月公开复核  {d['scores3'].at['public',d['winner']]:.4f}%",11,N,True)
    a.mid(762.5,356,"未参与选模，正式盲测未知",10.5,S)
    a.save("q3_pipeline")


if __name__ == "__main__":
    runs = data()
    task_io(runs)
    route_b(runs)
    ablation(runs)
