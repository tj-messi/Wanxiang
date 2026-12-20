"""15-page WPS presentation for pure-Antigravity Q3 A2 delivery (420 s notes)."""
from pathlib import Path
import json
from lxml import etree
from pptx import Presentation
from pptx.util import Inches as I, Pt
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
from PIL import Image
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
team = json.loads((ROOT / "team.json").read_text(encoding="utf-8-sig"))
summary = json.loads((ROOT / "q3_agy/summary_agy.json").read_text(encoding="utf-8"))
decision = json.loads((ROOT / "q3_agy/decision_agy.json").read_text(encoding="utf-8"))
lock = json.loads((ROOT / "q3_agy/stage2_lock_agy.json").read_text(encoding="utf-8"))
b_def = json.loads((ROOT / "q3_agy/stage2_2b_default.json").read_text(encoding="utf-8"))
b_sgl = json.loads((ROOT / "q3_agy/stage2_2b_single.json").read_text(encoding="utf-8"))
s2_res = json.loads((ROOT / "q3_agy/stage2_result_agy.json").read_text(encoding="utf-8"))
hmm_mat = json.loads((ROOT / "q3_agy/hmm_matrix_agy.json").read_text(encoding="utf-8"))

ta = summary["table_a_summary"]
b1 = summary["b1_12d_summary"]
b2 = summary["b2_89d_summary"]
dec = s2_res["december_public_check"]
ha = b_def["hmm_audit"]

deck = Presentation()
W = 40 / 3
deck.slide_width = I(W)
deck.slide_height = I(7.5)
N, O, G, B, IND, M, WHITE, PALE, PALE_O, PALE_G, LINE = (
    "1B365D", "C95200", "21774D", "2B6CB0", "5C6BC0",
    "48637B", "FFFFFF", "EFF4F8", "FFF5EE", "EFF7F2", "CFDDE7",
)
rgb = RGBColor.from_string
times = [15, 25, 35, 35, 30, 30, 25, 30, 40, 40, 35, 35, 25, 20, 0]
assert sum(times) == 420


def style(run, size, color, bold):
    run.font.name = "Microsoft YaHei"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    props = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        old = props.find(qn(tag))
        if old is not None:
            props.remove(old)
    etree.SubElement(props, qn("a:ea"), typeface="Microsoft YaHei")
    props.set("lang", "zh-CN")


def box(x, y, w, h, c, kind=MSO_SHAPE.RECTANGLE):
    shape = s.shapes.add_shape(kind, I(x), I(y), I(w), I(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(c)
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def label(x, y, w, h, content, pt=18, c=N, bold=False, align="left"):
    shape = s.shapes.add_textbox(I(x), I(y), I(w), I(h))
    f = shape.text_frame
    f.word_wrap = True
    f.auto_size = MSO_AUTO_SIZE.NONE
    f.margin_top = f.margin_bottom = f.margin_left = f.margin_right = 0
    f.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(content.splitlines()):
        p = f.add_paragraph() if i else f.paragraphs[0]
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
        p.space_before = p.space_after = Pt(0)
        p.line_spacing = 1.08
        r = p.add_run()
        r.text = line
        style(r, pt, c, bold)
    return f


def middle(x, y, w, h, content, pt=18, c=N, bold=True):
    label(x, y, w, h, content, pt, c, bold, "center")


def pic(name, x, y, w, h):
    path = next((ROOT / "figures").glob(name))
    with Image.open(path) as im:
        ratio = im.width / im.height
    width = min(w, h * ratio)
    s.shapes.add_picture(str(path), I(x + (w - width) / 2), I(y + (h - width / ratio) / 2), width=I(width))


def start(section, title, source, pt=25):
    global s
    s = deck.slides.add_slide(deck.slide_layouts[6])
    n = len(deck.slides)
    if n == 1:
        return
    box(0.51, 0.32, 0.42, 0.065, O)
    label(1.04, 0.17, 10.5, 0.32, section, 13, M, True)
    label(0.50, 0.54, 12.35, 0.65, title, pt, N, True)
    box(0.51, 1.31, 12.29, 0.016, LINE)
    box(0.51, 6.96, 12.29, 0.016, LINE)
    label(0.53, 7.00, 11.35, 0.34, source, 11, M)
    label(12.00, 6.98, 0.80, 0.38, f"{n:02} / {len(times)}", 12, N, True, "right")


def notes(content):
    i = len(deck.slides) - 1
    f = s.notes_slide.notes_text_frame
    f.clear()
    r = f.paragraphs[0].add_run()
    r.text = (f"建议 {times[i]} 秒。" if times[i] else "答辩备用，不计时。") + content
    style(r, 15, N, False)


def point(y, k, v, c=O, x=8.42, w=4.45):
    box(x, y + 0.08, 0.045, 1.14, c)
    label(x + 0.21, y, w - 0.21, 0.50, k, 20, c, True)
    label(x + 0.21, y + 0.53, w - 0.21, 0.82, v, 16, N)


def band(y, msg, c=N):
    box(0.50, y, 12.30, 0.72, c)
    middle(0.61, y, 12.08, 0.72, msg, 18, WHITE)


def flow(x, y, w, txt, c=N, h=0.72, pt=16):
    box(x, y, w, h, c)
    middle(x + 0.05, y, w - 0.10, h, txt, pt, WHITE if c not in (PALE, PALE_O, PALE_G) else N)


def arrow(x, y, w=0.30, h=0.36):
    box(x, y, w, h, "96AEC1", MSO_SHAPE.CHEVRON)


def pipeline(rel_path, summary_line):
    pic(rel_path, 0.50, 1.36, 12.30, 5.08)
    box(0.51, 6.49, 12.29, 0.43, PALE)
    middle(0.57, 6.48, 12.17, 0.43, summary_line, 15)


# ---------------------------------------------------------------------------
# P01: Cover
# ---------------------------------------------------------------------------
start("", "", "")
box(0, 0, W, 7.5, N)
box(0.75, 0.77, 0.66, 0.068, "F79346")
label(1.58, 0.58, 8.0, 0.43, "同济大学    /    随机过程期末汇报", 17, "D4E6F4", True)
label(0.72, 1.43, 12.0, 0.92, "基于随机过程视角的光伏功率预测：", 38, WHITE, True)
label(0.75, 2.45, 12.0, 0.62, "任务建模、工作流复现与纯生成式 HMM 验证", 26, "D8E8F4")
values = pd.read_csv(ROOT / "q1_q2_pvod/tables/q1/single_window.csv").y.to_numpy()
for i, v in enumerate(values):
    h = 0.035 + 1.6 * v / values.max()
    box(0.76 + 0.124 * i, 5.12 - h, 0.083, h, "F59251" if v > values.max() * 0.72 else "74AEC8")
label(0.77, 5.61, 7.8, 0.48, team["members"], 19, WHITE, True)
label(9.0, 5.61, 3.61, 0.48, team["date"], 18, WHITE, True, "right")
label(0.77, 6.27, 12.0, 0.51, "GitHub 个人账号：" + team["github"] + "     /     " + team["fork"], 16, "D8E8F4")
notes("大家好，我是朱俊泽。图中是光伏电站一天的实测功率。本次汇报围绕一个随机过程问题展开：拿到次日气象预报后，过去七天的历史观测还能带来什么增量？\n封面信息（不朗读）：" + team["date"] + "，" + team["members"] + "。")

# ---------------------------------------------------------------------------
# P02: Background & 3-part Roadmap
# ---------------------------------------------------------------------------
start("问题背景    /    07:00", "预测明天的光伏功率：历史观测能给天气预报补充什么？", "时间分配含开场与总结，第 15 页供答辩备用。", 25)
for i, (code, title, num, a, b, c) in enumerate([
    ("任务定义    /    01:15", "预测起点决定可用信息", "每天 96 点", "每 15 分钟记录一次功率", "严格区分历史、预报与事后实测", N),
    ("Q1 + Q2    /    02:00", "复现路线 B，场景对比", "32 个测试窗", "纯历史功率比较三种模型", "按预报辐照变化分层分析", G),
    ("Q3    /    03:45", "纯生成式 HMM 重做", "A2（零树模型）", "3p 热物理 + 标准化 D4 三态 HMM", "1–11 月六道门槛，12 月单次终检", O),
]):
    x = 0.50 + i * 4.22
    box(x, 1.82, 3.84, 3.75, PALE)
    box(x, 1.82, 3.84, 0.08, c)
    label(x + 0.26, 2.08, 3.40, 0.42, code, 17, c, True)
    label(x + 0.26, 2.67, 3.48, 0.51, title, 21, N, True)
    label(x + 0.26, 3.40, 3.40, 0.72, num, 28, c, True)
    label(x + 0.26, 4.39, 3.48, 0.91, a + "\n" + b, 15.5, M)
    if i < 2:
        arrow(x + 3.90, 3.47, 0.24, 0.42)
band(5.99, "1–11 月为复用内部验证，12 月仅作单次工程终检，正式冬季盲测仍未知。")
notes("电网需要提前安排次日发电计划。前两题先看仅凭历史功率能预测多准，并按天气变化比较误差；第三题完全从零重做纯生成式三态 HMM 与维纳收缩模型，严格隔离 12 月做预注册内部筛选。")

# ---------------------------------------------------------------------------
# P03: Task I/O (new pure-AGY diagram)
# ---------------------------------------------------------------------------
start("任务剖析    /    预测时可用的信息", "任务输入输出契约清晰分离：纯历史外推 vs 7 日历史 + 次日预报",
      "Q1/Q2: PVOD station00 (single_window.csv)  ·  Q3: Wanxiang_PV_Student (365 天 G_clear 参数，零 train.csv 泄露)", 24)
pipeline("ppt_diagrams/fig_ppt_task_io_agy_final.png",
         "15 分钟一点   |   一次输出 96 点，严禁读当日实测   |   分母隔离：训练峰值 5.125781 vs 装机 8 / 15 / 25 MW")
notes("上排是第一、二题，仅用过去 672 步功率外推未来 96 步，气象列只用于事后分组。下排是第三题，预测日零点可读 7 天历史和次日 5 列预报，定稿 A2 为零树模型纯生成式架构。两套数据的归一分母不同，不直接比较百分比。")

# ---------------------------------------------------------------------------
# P04-P07: Q1 & Q2 (preserved intact!)
# ---------------------------------------------------------------------------
start("Q1 + Q2    /    明月·万象路线 B", "路线 B 以 60/20/20 滚动评测对比三类纯功率模型：持续性、线性与树模型",
      "Wanxiang  ·  packages/energy-expert/examples/pvod_models_pipeline.py  ·  q2/selection.json、ranking.csv", 24)
pipeline("ppt_diagrams/fig_ppt_q12_pipeline_codex.png",
         "版本 065315cc    |    过去 672 步预测未来 96 步    |    验证段和测试段内权重冻结，只更新可见历史")
notes("原始序列有重复时间和缺口。我们去重后保留最后一段连续观测，不插值，再按六比二比二划分。三种模型分别重放昨日曲线、滞后线性加权与树模型纠偏，后两种只在训练段内滚动搜索。进入测试段后历史窗口前移，权重保持不变。")

start("Q1    /    明月·万象路线 B", "AutoRidge 领跑纯功率评测，测试 MAE 比 SeasonalNaive 低 6.0%",
      "PVOD station00  ·  Wanxiang 065315cc  ·  q1/ranking.csv、single_window.csv", 24)
pic("fig1_q1_window.png", 0.37, 1.63, 7.91, 4.83)
point(1.67, "0.350358  对  0.372719", "测试 MAE，32 个完整窗\n验证排名同样为第一、第二")
point(3.37, "每次预测 96 点", "每 15 分钟一点，步长 96\n验证和测试段内冻结权重", G)
point(5.07, "气象不进入模型", "预测时只读已知功率\n图示窗口按种子 42 抽取", N)
notes("左图是固定种子抽出的一个测试窗。汇总三十二窗，AutoRidge 在验证和测试都排第一，平均绝对误差从 0.372719 降到 0.350358，相对降幅 6.0%。接下来按预报辐照变化分组观察。")

start("Q2    /    本样本的分组结果", "平均 MAE 随场景反转，小变化组 RMSE 仍由 AutoRidge 领先",
      "训练段相邻预报辐照和绝对差中位数 709.28  ·  q2/change.csv、paired.csv、power_check.csv", 25)
pic("fig2*_a_codex.png", 0.42, 1.41, 7.65, 5.39)
point(1.58, "小变化 5/8，大变化 15/24", "前者为朴素法胜窗，后者为岭回归\n删任一窗不改组内平均 MAE 方向", G, 8.02, 4.88)
point(3.33, "小变化全天 RMSE", "AutoRidge  0.299542\nSeasonalNaive  0.311156", O, 8.02, 4.88)
point(5.03, "AutoLGBM 仅限本配置", "原始 MAE  0.902125\n负值置零后  0.841281（事后）", N, 8.02, 4.88)
notes("按相邻两窗预报辐照总和绝对差分组，阈值取训练段中位数 709.28。小变化组朴素法平均 MAE 胜 5/8 窗，大变化组岭回归胜 15/24 窗；但小变化组全天 RMSE 仍由岭回归领先。树模型负值置零只作事后复算。")

start("Q2    /    最大误差窗", "6 月 7 日起的辐照骤增窗中，纯功率预测没跟上出力上升",
      "2019-06-07 17:45 起  ·  验证冠军 AutoRidge 的最大测试 MAE 窗  ·  q2/worst_window.csv、opposite.csv", 24)
pic("fig2*_b_codex.png", 0.33, 1.46, 7.65, 5.23)
point(1.56, "实测辐照和增加 12,843", "相对紧前 96 点\n预报辐照和也增加 14,394.16", G, 8.05, 4.76)
point(3.24, "平均功率 0.898 → 1.421", "AutoRidge 仅预测 0.695\n该窗 MAE 为 0.725949", O, 8.05, 4.76)
point(4.98, "引入次日预报后呢？", "32 窗中有 3 窗变化方向相反\n个例引出第三题检验", N, 8.05, 4.76)
notes("这是验证冠军岭回归测试误差最大的一窗。预报与实测辐照均大幅上升，纯功率外推只预测 0.695，远低于实测均值 1.421。这自然引出第三题：给出次日预报后，历史观测还能提供什么信息？")

# ---------------------------------------------------------------------------
# P08: Q3 EDA Discovery & Pre-registered Timeline (pure AGY)
# ---------------------------------------------------------------------------
start("Q3    /    法医级诊断与时间线", "1–11 月从零 EDA：误差近无记忆，强信号来自昨日天气态延续",
      "q3_agy/eda_stochastic.py、eda_summary.json  ·  仅读 2025-01-01 至 11-29 白名单字节区间，零 12 月读取", 24)
cards_p8 = [
    (0.50, "3p 热物理律", "0.3066%", "R² = 0.9988 · 零削峰\n日照边界 333/333 同步", N),
    (3.62, "日内波形相关", "+0.417", "相位峰严格 τ = 0\n存在同单位维纳收缩空间", B),
    (6.74, "严格一阶 HMM", "p = 0.491", "二阶检验 G² = 11.45\nBIC 共享转移优 80.1", IND),
    (9.86, "跨日偏相关", "+0.390", "AC(e_k) 仅 0.047\n昨日 k_day 延续极显著", G),
]
for x, head_t, big, sub, c in cards_p8:
    box(x, 1.56, 2.94, 2.02, PALE)
    box(x, 1.56, 2.94, 0.07, c)
    middle(x + 0.10, 1.72, 2.74, 0.36, head_t, 16, c, True)
    middle(x + 0.10, 2.13, 2.74, 0.64, big, 27, c, True)
    middle(x + 0.10, 2.83, 2.74, 0.66, sub, 13.5, M, False)

middle(0.50, 3.84, 12.30, 0.42, "预注册验证时间线（1–11 月内部筛选与 12 月单次工程终检严格隔离）", 17, N, True)
for x, w, t, sub, c in [
    (0.50, 2.62, "表 A：F1–F7 扩窗", "175 日 / 525 例", N),
    (3.48, 2.48, "表 B：F5 单次冻结", "B1 12 日 / B2 89 日", B),
    (6.32, 1.92, "门禁 3 锁模", "锁定纯生成 A2", O),
    (8.60, 2.04, "12 月工程终检", "4 日 12 例（唯一）", G),
    (11.00, 1.80, "正式盲测", "结果未知", M),
]:
    flow(x, 4.46, w, t, c, 0.80, 15.5)
    middle(x, 5.30, w, 0.46, sub, 14, M, False)
    if x < 10.9:
        arrow(x + w + 0.05, 4.68, 0.24, 0.32)
band(5.98, "1–11 月经过 EDA 与多轮筛选复用，U_bonf / U_sim 仅作内部筛选判据。")
notes("纯 Antigravity 从零诊断 1–11 月数据发现：3 参数光伏热物理律误差仅 0.3066%；NWP 日均误差几乎无跨日记忆，真正强信号来自昨日天气状态的一阶马尔可夫延续。下面按严格隔离的扩窗、冻结回放和门禁 3 流程完成锁模。")

# ---------------------------------------------------------------------------
# P09: Q3 Pure-AGY A2 Pipeline Architecture Diagram
# ---------------------------------------------------------------------------
start("Q3    /    纯生成式 A2 架构", "五阶段严格因果管线：标准化 D4 三态 HMM + 1 参功率域维纳收缩",
      "q3_agy/solution_agy.py (8271801b…)  ·  零树模型、零监督特征回填、纯 numpy / pandas / scipy / sklearn", 24)
pipeline("ppt_diagrams/fig_ppt_q3_pipeline_agy_final.png",
         "精确口径：拟合 HMM 后验下 k_day 条件中位数经线性维纳收缩与热物理映射，不称“槽级精确 L1 贝叶斯最优”")
notes("A2 由五个严格因果阶段构成：输入 7 天历史与 5 列次日预报；经 3 参数热物理律与天文晴空包络生成四维特征；折内 z-score 标准化后在三条独立站点序列上跑共享 3 态 HMM；目标日做 7 步前向滤波与 2 维 NWP 边缘似然更新并求混合中位数；最后用单标量功率域维纳收缩映射回功率并裁剪置零。")

# ---------------------------------------------------------------------------
# P10: Q3 Main Results & 7-Pair Attribution (fig3)
# ---------------------------------------------------------------------------
start("Q3    /    预注册结果与归因", "六道硬门槛 6/6 全过：锁定 A2（表 A 2.7651%），区分已证实与零结论",
      "含夜间，三站等权，单位 %  ·  q3_agy/summary_agy.json、decision_agy.json  ·  B=2000 同步 7 日块自助法", 24)
pic("fig3_q3_ablation_ladder.png", 0.45, 1.38, 12.40, 4.55)
for i, (c, txt) in enumerate([
    (O, f"表 A：A2 {ta['A2']['nMAE_pct']:.4f}%\n胜 B1_Ridge −0.4837 pp · 7/7 折"),
    (B, "A2 − A1 = −0.0128 pp\n62.75% 来自 F4；B1/B2 持平"),
    (M, "A3 / StateWiener / A6−A5\n95% CI 全部跨 0（零结论）"),
]):
    x = 0.51 + i * 4.13
    box(x, 6.00, 4.02, 0.045, c)
    middle(x, 6.06, 4.02, 0.80, txt, 15, c)
notes("左图比较 1–11 月内部验证三表。A1 到 A6 全部通过六道门槛；A2 与 A3 表 A 仅差 0.000038 个百分点，按 B1 更低且 1 参更简洁锁定 A2。右图给出 7 组配对净效应：必须诚实说明，A2 胜 A1 有 62.75% 来自单折 F4，冻结秋窗基本持平；A3 相关三组区间全部跨 0，属零结论。")

# ---------------------------------------------------------------------------
# P11: Standardized D4 HMM Audit + A2 vs A4 Trade-off
# ---------------------------------------------------------------------------
start("Q3    /    HMM 审计与权衡", "z-score 标准化恢复爬坡辨识力；如实披露 A2 与 A4 的季节/站点权衡",
      "q3_agy/hmm_audit_agy.csv、stage2_2b_default.json、summary_agy.json  ·  未正则标准化协方差实测", 24)
# Left card: HMM health metrics
box(0.51, 1.56, 5.95, 4.16, PALE)
box(0.51, 1.56, 5.95, 0.07, IND)
label(0.76, 1.72, 5.45, 0.44, "标准化 D4 K=3 共享 HMM（7 折 + 365d 全过）", 16.0, IND, True)
hmm_items = [
    ("态占比（阴 / 多云 / 晴）", f"{ha['overall_share'][0]:.3f} / {ha['overall_share'][1]:.3f} / {ha['overall_share'][2]:.3f}"),
    ("原始均值 μ0（晴空指数）", f"{ha['mu0_orig'][0]:.3f} / {ha['mu0_orig'][1]:.3f} / {ha['mu0_orig'][2]:.3f}"),
    ("共享转移对角（驻留率）", f"{ha['trans_diag'][0]:.3f} / {ha['trans_diag'][1]:.3f} / {ha['trans_diag'][2]:.3f}"),
    ("未正则 min_eig（> 0.001）", f"{ha['raw_min_eig']:.5f}（F1–F7 均 ≥ 0.00180）"),
    ("未正则 max_cond（≤ 1000）", f"{ha['raw_max_cond']:.1f}（F1–F7 均 ≤ 401.0）"),
    ("365d 因果滤波高置信占比", f"{ha['train_causal_high_conf_ge_060']*100:.1f}%（熵 {ha['train_causal_mean_entropy']:.3f}）"),
    ("21/21 物理单调复验", "初始违背 0 · 回退 0 · 最终违背 0"),
]
for idx_i, (k_txt, v_txt) in enumerate(hmm_items):
    ry = 2.26 + idx_i * 0.47
    label(0.76, ry, 2.75, 0.40, k_txt, 13.5, M, True)
    label(3.48, ry, 2.80, 0.40, v_txt, 13.5, N, False, "right")

# Right card: A2 vs A4 trade-off
box(6.78, 1.56, 6.02, 4.16, PALE_O)
box(6.78, 1.56, 6.02, 0.07, O)
label(7.03, 1.72, 5.52, 0.44, "A2（锁定）vs A4（0.5·A2 + 0.5·T_pool）权衡", 17.5, O, True)
trade_items = [
    ("表 A（175 日 / 7 折）", f"A2 {ta['A2']['nMAE_pct']:.4f}%  优  A4 {ta['A4']['nMAE_pct']:.4f}%", "+0.0156"),
    ("表 A C 站（25 MW）", "A2 2.5782%  优  A4 2.6584%", "+0.0802"),
    ("F1 / F5 / F7 单折", "A4 在三折均低于 A2", "更低"),
    ("B1_12d（12 日小样本）", f"A4 {b1['A4']['nMAE_pct']:.4f}%  优  A2 {b1['A2']['nMAE_pct']:.4f}%", "−0.1731"),
    ("B2_89d（89 日冻结）", f"A4 {b2['A4']['nMAE_pct']:.4f}%  优  A2 {b2['A2']['nMAE_pct']:.4f}%", "−0.0255"),
    ("M10–M11 合并偏置", "A2 −0.300% vs A4 −0.424%", "−0.1231"),
    ("α_global 跨季轨迹", "0.90 → 0.60 → 0.75 → 0.85", "存在漂移"),
]
for idx_i, (k_txt, v_txt, d_txt) in enumerate(trade_items):
    ry = 2.26 + idx_i * 0.47
    label(7.03, ry, 2.20, 0.40, k_txt, 13.0, M, True)
    label(9.18, ry, 2.48, 0.40, v_txt, 12.6, N, False, "center")
    label(11.68, ry, 0.92, 0.40, d_txt, 12.6, O if idx_i in (0, 1, 5, 6) else G, True, "right")

band(5.98, "严守预注册纪律：不因 B1/B2/F7 见分改选 A4；保留 A2 的秋末低偏置与纯生成式简洁性。")
notes("EM 前 z-score 标准化解决了未标准化正则压聋爬坡通道的问题，7 折与全年 365 天未正则协方差全部稳健通过硬门槛。右侧如实并列 A2 与 A4 的权衡：A4 在 B1、B2 与 F1/F5/F7 占优，但表 A 落后 A2 且 C 站被树模型拖高，严守预注册不事后改选。")

# ---------------------------------------------------------------------------
# P12: Figure 4 (HMM Matrix, F1-F7, Drift & Dec Public Check)
# ---------------------------------------------------------------------------
start("Q3    /    跨季漂移与工程终检", "A2 在 M10–M11 负偏最小；12 月单次终检 1.9778%（非盲测）",
      "q3_agy/summary_agy.json、hmm_matrix_agy.json、stage2_result_agy.json  ·  12 月仅运行一次未改 run.py", 24)
pic("fig4_q3_diagnostics_and_case.png", 0.35, 1.38, 12.60, 4.52)
for x, w, c, lines in [
    (0.51, 3.88, G, "B2_89d 秋末漂移偏差\nA2 −0.3004%（各模型最小）\nB1_Ridge −1.9304%"),
    (4.56, 3.92, B, "α_global 跨季波动\nF1–F2 0.90 → F6 0.60 → 全年 0.85\n提示冬季需关注单标量漂移"),
    (8.65, 4.15, O, f"12 月单次工程终检（非盲测）\nA {dec['site_summary']['A']['solution_nMAE_pct']:.3f}% · B {dec['site_summary']['B']['solution_nMAE_pct']:.3f}% · C {dec['site_summary']['C']['solution_nMAE_pct']:.3f}%\n12-07 B/C 正偏 +4.58% / +5.15%"),
]:
    box(x, 5.96, w, 0.045, c)
    middle(x, 6.02, w, 0.88, lines, 14.5, c)
notes("图中五张子图汇总了核心诊断：365 天三态转移矩阵驻留率均大于 0.64；F4 单折主导了 A2 胜 A1；α_global 从夏秋 0.60 回升到全年 0.85；B2 秋末 A2 负偏最小。右上 12 月终检 1.9778%，优于 SeasonalNaive，但 12-07 B/C 两站正偏显著，正式盲测仍未知。")

# ---------------------------------------------------------------------------
# P13: Interface, Performance & Repo Reproducibility
# ---------------------------------------------------------------------------
start("Q3    /    接口与复现", "原版 run.py 未改；A2 双环境全年 ≤ 11.1 s，76,032 点零误差对齐",
      "q3_agy/stage2_lock_agy.json、stage2_2b_*.json、stage2_result_agy.json  ·  SHA-256 逐字节一致", 24)
flow(0.52, 1.56, 3.00, "fit(train)", N, 0.72)
arrow(3.64, 1.75, 0.28, 0.34)
flow(4.04, 1.56, 5.34, "predict(model, history, forecast)", G, 0.72)
arrow(9.50, 1.75, 0.28, 0.34)
flow(9.90, 1.56, 2.90, "(96,) 有限 MW", N, 0.72)
middle(0.52, 2.33, 3.00, 0.42, "纯生成式，零磁盘 I/O", 14, M, False)
middle(4.04, 2.33, 5.34, 0.42, "严格 5 列 forecast + 8 列 history", 14, M, False)
middle(9.90, 2.33, 2.90, 0.42, "裁剪 [0, C]，夜间严格 0.0", 14, M, False)

box(0.52, 2.92, 5.88, 3.74, PALE)
label(0.78, 3.08, 5.35, 0.46, "Stage 2 工程硬验收（全项通过）", 19, N, True)
eng_rows = [
    ("全量等价（792 例 / 76,032 点）", "7.105×10"),
    ("默认 BLAS（365d + 36 例）", f"{b_def['total_seconds']:.2f} s ≤ 30 s"),
    ("单线程 BLAS（365d + 36 例）", f"{b_sgl['total_seconds']:.2f} s ≤ 30 s"),
    ("打乱行序 / 逆序调用差", "严格 0.0 MW"),
    ("原版 run.py / train.csv", "SHA-256 零变动"),
]
for i, (k, v) in enumerate(eng_rows):
    ry = 3.68 + i * 0.56
    label(0.78, ry, 3.20, 0.44, k, 14.5, M)
    fld = label(3.85, ry, 2.35, 0.44, v, 14.5, G, True, "right")
    if "7.105" in v:
        exp = fld.paragraphs[0].add_run()
        exp.text = "−15"
        style(exp, 14.5, G, True)
        exp._r.get_or_add_rPr().set("baseline", "30000")
        unit = fld.paragraphs[0].add_run()
        unit.text = " MW"
        style(unit, 14.5, G, True)

box(6.72, 2.92, 6.08, 3.74, PALE_G)
label(6.98, 3.08, 5.55, 0.46, team["github"] + "/Wanxiang", 19, N, True)
label(6.98, 3.56, 5.55, 0.40, "stochastic_process_final/", 15.5, O, True)
dirs = [
    ("Wanxiang_PV_Student/", "锁定 A2 与未改 run.py"),
    ("q1_q2_pvod/", "路线 B 复现与误差表"),
    ("q3_agy/", "EDA、实验、锁模与脚本"),
    ("figures/ report/ slides/", "纯数据图、报告与 PPTX"),
]
for i, (dp, desc) in enumerate(dirs):
    ry = 4.10 + i * 0.48
    box(6.98, ry + 0.16, 0.09, 0.09, G)
    label(7.18, ry, 2.72, 0.42, dp, 14.0, N, True)
    label(9.92, ry, 2.66, 0.42, desc, 13.5, M, False, "right")
label(6.98, 6.08, 5.55, 0.44, "复现：从课程包补入 train.csv 后运行 python run.py", 14.0, N, True)
notes("正式 solution.py 与锁定 solution_agy.py 逐字节一致。向量化实现把全年拟合加 36 例预测压到约 11 秒，留出近 2.7 倍余量。76,032 个验证点最大差仅 7.105 乘 10 的负 15 次方 MW，逆序和打乱行序差均为零。")

# ---------------------------------------------------------------------------
# P14: Summary & Future Work
# ---------------------------------------------------------------------------
start("总结    /    后续检验", "纯生成式 A2：表 A 2.7651%（−0.4837 pp），严守全部诚实边界",
      "12 月单次终检 1.9778%（较 SeasonalNaive −0.4949 pp）不参与改选；正式盲测结果未知。", 24)
for i, (a, b, d_txt, c) in enumerate([
    ("Q1", "总体 MAE 降 6.0%", "PVOD 路线 B：AutoRidge 0.350358 vs 0.372719", N),
    ("Q2", "小变化组两指标分歧", "MAE 选朴素法（5/8 窗），RMSE 选岭回归（0.2995 vs 0.3112）", G),
    ("Q3", "锁定纯生成式 A2", "表 A 2.7651% · B2 2.3970% · 12 月终检 1.9778%（非盲测）", O),
]):
    y = 1.62 + i * 1.06
    flow(0.53, y, 1.25, a, c, 0.86, 18)
    box(1.78, y, 11.02, 0.86, PALE)
    label(2.10, y, 4.30, 0.86, b, 20, c, True)
    label(6.48, y, 6.18, 0.86, d_txt, 15.5, N)
for x, c, title, detail in [
    (0.53, N, "后续 1   冬季预注册 α 自适应检验", "检验随季节因果滚动更新 α_global 能否缓解夏→冬漂移。"),
    (6.84, G, "后续 2   独立验证 A2 vs A4 权重", "在全新冬季盲测上检验纯生成 A2 与混合 A4 的互补收益。"),
]:
    box(x, 5.16, 5.95, 0.045, c)
    label(x + 0.08, 5.38, 5.84, 0.48, title, 18, c, True)
    label(x + 0.08, 5.96, 5.84, 0.62, detail, 15.5, N)
notes("总结三题：前两题复现纯历史基线并揭示指标分歧；第三题从零构建纯生成式 A2，表 A 降 0.4837 个百分点，全年双环境约 11 秒。我们也完整披露了 F4 集中性、A3 零结论、A2 与 A4 权衡及冬季盲测未知。谢谢各位老师同学！")

# ---------------------------------------------------------------------------
# P15: Backup Q&A (all 4 Gate 3 red-team questions)
# ---------------------------------------------------------------------------
start("备用    /    答辩速查", "答辩四问：A4 权衡、维纳增益集中性、A3 零结论与 12 月边界",
      "证据：q3_agy/summary_agy.json、decision_agy.json、stage2_lock_agy.json、stage2_result_agy.json", 24)
qa = [
    ("为什么不事后改选 A4？",
     "A4 虽在 B1/B2/F7 数值更低，但表 A 劣于 A2 +0.0156 pp（C 站被 T_pool 拖高 +0.0802 pp），\n且 M10–M11 负偏更大（−0.4235% vs −0.3004%）。严守预注册不看分改选。"),
    ("A2 − A1 维纳增益稳健吗？",
     "表 A 净降 −0.0128 pp（CI 不跨 0，胜 6/7 折），但 62.75% 来自单折 F4（−0.0561 pp）；\n冻结秋窗 B1/B2 持平（+0.0021 / +0.0006 pp）。故保留 A1 消融对照，不夸大贡献。"),
    ("3 档 k_day_nwp (A3) 如何定性？",
     "A3 − A2 = +0.000038 pp、A3 − StateWiener = +0.002450 pp、A6 − A5 = −0.000163 pp，\n三组 95% CI 全部跨 0，严格记为未证实/零结论。"),
    ("12 月 1.9778% 等于盲测吗？",
     "不是。仅 4 日 12 例已接触数据（误差集中 12-07 B/C 正偏 +4.58%/+5.15%），\n只作唯一一次工程终检，不参与调参或回选，正式盲测仍未知。"),
]
for i, (q_txt, a_txt) in enumerate(qa):
    y = 1.61 + i * 1.29
    box(0.51, y, 12.29, 1.14, PALE if i % 2 == 0 else WHITE)
    label(0.70, y, 0.65, 1.14, f"0{i + 1}", 21, O, True)
    label(1.36, y, 3.60, 1.14, q_txt, 17, N, True)
    label(5.05, y, 7.62, 1.14, a_txt, 14.0, N)
notes("答辩备用页，不计时。如评委追问“为什么不用精确 L1”，说明 A2 精确定义是拟合 HMM 后验下 k_day 条件中位数经线性维纳收缩与热物理映射；如追问数据泄漏，展示目标日突变重算 d4/z 差 0.0 MW、逆序差 0.0 MW。")

deck.core_properties.author = "随机过程课程小组"
deck.core_properties.title = "基于随机过程视角的光伏功率预测：任务建模、工作流复现与纯生成式 HMM 验证"
assert len(deck.slides) == len(times) == 15
deck.save(OUT / "随机过程期末汇报.pptx")
print("SAVED:", OUT / "随机过程期末汇报.pptx", "slides=", len(deck.slides), "notes_s=", sum(times))
