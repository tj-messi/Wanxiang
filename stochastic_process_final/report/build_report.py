"""Build the 11-page Tongji report from frozen experiment outputs. WPS only opens a temporary copy."""
from pathlib import Path
import sys
import json
import shutil
import pandas as pd
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
from omml_utils import omath, msub, mfrac, mnary, mdelim

template = OUT / "同济大学报告模板.docx"
target = OUT / "随机过程期末作业报告.docx"
team = json.loads((ROOT / "team.json").read_text(encoding="utf-8-sig"))
pv = ROOT / "q1_q2_pvod" / "tables"

# Auto-detect q3_hmm (published clone) vs q3_agy (working copy)
if (ROOT / "q3_hmm").exists():
    Q3_DIR = ROOT / "q3_hmm"
    Q3_FILES = {
        "summary": "summary.json",
        "decision": "decision.json",
        "lock": "stage2_lock.json",
        "result": "stage2_result.json",
        "b_def": "stage2_2b_default.json",
        "b_sgl": "stage2_2b_single.json",
        "transfer": "q2_transfer_summary.json",
    }
else:
    Q3_DIR = ROOT / "q3_agy"
    Q3_FILES = {
        "summary": "summary_agy.json",
        "decision": "decision_agy.json",
        "lock": "stage2_lock_agy.json",
        "result": "stage2_result_agy.json",
        "b_def": "stage2_2b_default.json",
        "b_sgl": "stage2_2b_single.json",
        "transfer": "q2_transfer_summary.json",
    }

doc = Document(template)
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Cm(2.25)
sec.top_margin = sec.bottom_margin = Cm(2.2)
sec.header_distance = sec.footer_distance = Cm(1.2)
sec.different_first_page_header_footer = True
grid = sec._sectPr.find(qn("w:docGrid"))
if grid is not None:
    sec._sectPr.remove(grid)

navy, muted, ink, accent = "1B365D", "50677F", "213245", "AC4400"
center = Align.CENTER


def xml(tag, **attrs):
    el = OxmlElement("w:" + tag)
    for k, v in attrs.items():
        el.set(qn("w:" + k), str(v))
    return el


def text(p, s, size=11, color=ink, bold=False, face=None):
    r = p.add_run(str(s))
    face = face or ("微软雅黑" if bold else "宋体")
    r.font.name = "Calibri" if face != "Consolas" else face
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = RGBColor.from_string(color)
    r._r.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), face)


def fmt(p, align, before, after, line):
    f = p.paragraph_format
    p.alignment = align
    f.space_before = Pt(before)
    f.space_after = Pt(after)
    f.line_spacing = line
    f.first_line_indent = Pt(0)
    f.widow_control = False
    return p


def para(s, size=11.0, color=ink, bold=False, before=0, after=5, align=Align.JUSTIFY, line=1.28, face=None):
    p = fmt(doc.add_paragraph(), align, before, after, line)
    text(p, s, size, color, bold, face)
    return p


def page(title):
    p = para(title, 18.5, navy, True, after=10, align=Align.LEFT)
    p.paragraph_format.page_break_before = True
    p._p.get_or_add_pPr().append(xml("outlineLvl", val=0))


def head(s):
    para(s, 12.5, navy, True, before=5, after=3.5, align=Align.LEFT)


def note(s):
    para(s, 9.5, muted, after=5, line=1.16)


def eq(*parts):
    fmt(doc.add_paragraph(), center, 3, 7, 1.1)._p.append(omath(list(parts)))


def fig(n, caption, width=16.2):
    path = next((ROOT / "figures").glob(f"fig{n}_*.png")) if n in [1, 3] else next(
        p for p in (ROOT / "figures").glob(f"fig{n}_*.png") if "codex" not in p.name
    )
    fmt(doc.add_paragraph(), center, 3, 1, 1.0).add_run().add_picture(str(path), width=Cm(width))
    para(f"图 {n}   {caption}", 9.6, muted, align=center, after=6, line=1.13)


def table(headers, rows, widths, size=10.0, highlight=None, pad=None):
    t = doc.add_table(rows=0, cols=len(headers))
    t.autofit = False
    for col, w in zip(t.columns, widths):
        col.width = Cm(16.4 * w / sum(widths))
    border = xml("tblBorders")
    for side in ["top", "bottom", "insideH", "insideV", "left", "right"]:
        border.append(xml(side, val="single" if side in ["top", "bottom"] else "nil", sz=11, color=navy))
    t._tbl.tblPr.append(border)
    cell_pad = (1.5 if len(headers) >= 8 else 2.6) if pad is None else pad
    for i, row in enumerate([headers, *rows]):
        cells = t.add_row().cells
        for j, (c, v, w) in enumerate(zip(cells, row, widths)):
            c.width = Cm(16.4 * w / sum(widths))
            p = fmt(c.paragraphs[0], Align.LEFT if j == 0 or len(headers) == 2 else center, cell_pad, cell_pad, 1.08)
            hot = highlight is not None and row[0] == highlight
            text(p, v, size, accent if hot else navy if not i else ink, not i or hot)
            if i == 0:
                b = xml("tcBorders")
                b.append(xml("bottom", val="single", sz=6, color=muted))
                c._tc.get_or_add_tcPr().append(b)
    fmt(doc.add_paragraph(), center, 0, 0, Pt(2.5 if pad is not None else 5))


def cover():
    for p in doc.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    for t in doc.tables:
        t._tbl.getparent().remove(t._tbl)
    for part in [sec.first_page_header, sec.first_page_footer, sec.header, sec.footer]:
        part.paragraphs[0].clear()
    text(fmt(sec.header.paragraphs[0], Align.RIGHT, 0, 0, 1.0), "同济大学    /    随机过程    /    光伏功率预测与随机过程建模", 9, muted)
    foot = fmt(sec.footer.paragraphs[0], center, 0, 0, 1.0)
    foot._p.append(xml("fldSimple", instr="PAGE"))
    para("随机过程   /   期末实验报告", 16, muted, True, before=38, after=16, align=center)
    para("基于随机过程建模的光伏功率预测与分析", 23, navy, True, after=10, align=center)
    para("工作流复现、多方法双场景比较与自主建模验证", 15, navy, after=54, align=center)
    para(team["members"], 15, navy, True, after=15, align=center)
    para("小组 GitHub 账号：" + team["github"], 12, ink, after=6, align=center)
    para(team["fork"], 12, navy, after=8, align=center)
    para(pd.Timestamp(team["date"]).strftime("%Y年%m月%d日"), 13, muted, before=28, align=center)

    page("目录与小组信息")
    table(["章次与内容", "起始页"], [
        ["第一章　任务背景与随机过程建模框架", 3],
        ["第二章　第一题：Agentic Workflow 复现与滚动预测", 4],
        ["第三章　第二题：五方法 × 2×3 交叉场景分析", 5],
        ["第四章　第三题：Spectral-Bayes HMM 与昼间掩码 OU 预测实现", 7],
        ["第五章　总结与参考文献", 11],
    ], [13, 3], 10.0, pad=1.9)
    head("小组信息")
    table(["项目", "内容"], [
        ["小组 GitHub 账号", team["github"]],
        ["Fork 仓库地址", team["fork"]],
        ["小组成员与学号", team["members"]],
        ["具体分工", team["contribution"]],
        ["汇报日期", team["date"]],
    ], [4.5, 12], 9.6, pad=1.9)
    head("摘要")
    para("本报告围绕光伏电站次日功率预测开展三项递进实验。第一题按明月·万象路线 B 复现 SeasonalNaive 与 AutoRidge 的 Agentic Workflow 三阶段滚动评测（训练集内调参、验证集误差选型、测试集冻结评估），AutoRidge 测试 MAE 为 0.350358，较昨日重放降低 6.0%。", 9.8, after=3.2, line=1.20)
    para("第二题弃用昨日重放，在同一流水线内运行 3 个纯历史模型（RidgeHist、Theta、LGBMHist）与 2 个天气融合模型（RidgeNWP、LGBMNWP），按天气变化（平稳/剧烈）与输入窗口（小窗 3 天 / 中窗 6 天 / 大窗 14 天）交叉出 6 个场景（统一预测次日 96 步）：RidgeNWP 六格全胜（6 天中窗即吃掉主要增益，剧烈天 14d 较纯历史降 22.8%）；Theta 呈短窗崩溃（1.20–1.44）、14d 逆袭成纯历史第一；LGBMHist 在 6d 最优而 14d 过拟合退化；双典型日剖析显示“预报准时纯历史严重滞后”与“预报低估时天气模型受牵连”。", 9.8, after=3.2, line=1.20)
    para("第三题围绕“参数未知的 HMM 结合频谱-温光耦合特征与随机过程平滑能否进一步突破次日预测精度上限”开展自主研究。本组独立设计并实现单文件原创模型 Spectral-Bayes HMM + Masked-OU Wiener：非对称分位数晴空包络、31 维频谱/温光耦合 Bayes 因子融合 3 态 HMM（固定种子 42 与 11/29/47）、昼间掩码 OU 多尺度核平滑及 5 点 Gauss-Hermite 功率空间混合中位数解码。1–11 月 7 折主验证（175 天）nMAE 降至 2.3973%，较官方岭回归基线（3.2488%）降 0.8515 pp（−26.2%），7/7 折全胜两阶段条件 HMM（2.7651%，−0.3678 pp）与上一版 TimeXer-HMM v1（2.7442%，−0.3470 pp，95% CI [−0.4682, −0.2214]），样本外隐状态准确率 91.8%，正午低估收窄 56.2%（−1.48% → −0.65%）；12 月 12 例本地自测降至 1.3842%（较昨日重放降 44.0%）。", 9.7, after=3.0, line=1.20)
    note("关键词：离散时间随机过程；Agentic Workflow；滚动评测；天气融合；隐马尔可夫模型；光伏功率预测")


def intro():
    page("第一章　任务背景与随机过程建模框架")
    head("1.1　预测起点与可用信息边界")
    para("将场站 s 每 15 分钟记录的功率序列记为 Y，视为离散时间随机过程的一条样本路径。太阳高度角赋予功率稳定的昼夜周期，而云团演化和天气过程切换会造成整段幅值起伏与高频波动。光伏预测研究常同时利用历史功率与数值气象预报（NWP）[1]。本文首先明确各题预测起点可见的信息集合：")
    eq(msub("Ŷ", "s,t+h"), " = ", msub("f", "h"), "(", msub("I", "s,t"), "),     h = 1, …, H")
    para("第一题严格采用纯历史设定，信息集 I 仅含目标站过去 7 天（672 步）功率，预测未来 96 步；第二题在同一滚动流水线中对比纯历史方法（仅用历史功率）与严格因果的天气融合方法（额外使用预测日已知的 7 列 NWP 预报，严禁读取未来实测气象 lmd_*）；第三题在预测日 d 开始时同时获得过去 7 天完整观测 H（含实测与预报辐照、温度及功率）与当天 96 点预报 F（nwp_ghi、nwp_temp），一次输出全天 96 个 MW 功率预测值。")
    eq(msub("Ŷ", "s,t+h"), " = ", msub("Y", "s,t+h−96"))
    head("1.2　已知天气预报后，历史观测是否仍有增量？")
    para("第三题的数据由参数未知的隐马尔可夫模型（HMM）按日驱动不可观测天气状态 Z 演化生成。即便天气状态满足一阶马尔可夫性，观测功率序列本身也未必满足同样性质；更重要的是，当次日天气预报已给出后，历史观测是否还能凭借隐状态的持续性提供额外信息？这一问题需要通过受控对照加以检验。")
    eq("P(", msub("Z", "d"), " | ", msub("Z", "1:d−1"), ") = P(", msub("Z", "d"), " | ", msub("Z", "d−1"), ")")
    para("在绝对误差（L1 / MAE）损失下，条件中位数是理论最优点预测 [3]。本文比较“仅使用次日预报”“直接迁移通用天气模型”与“三态 HMM 滤波融合历史隐状态”三类方案，检验天气隐状态推断在已知预报后的实际增益。")
    head("1.3　统一评分口径与归一化分母")
    eq("MAE = ", mfrac("1", "n"), mnary("∑", "i=1", "n", ["|", msub("Ŷ", "i"), " − ", msub("Y", "i"), "|"]))
    para("RMSE 为同批预测点的均方根误差，对大偏差赋予更高惩罚。第一、二题原始功率未标注装机容量，相对误差统一以训练集峰值 5.125781 为分母；第三题按各站装机容量（8、15、25 MW）归一化并三站等权计算 nMAE（%）。两类数据集的百分比不直接混比。下文 pp 表示百分点，差值均定义为前者减后者。")


def pvod():
    # Chapter 2: Q1 (Page 4)
    page("第二章　第一题：Agentic Workflow 复现与滚动预测")
    head("2.1　三阶段滚动评测机制（train_validation_test）")
    para("固定明月·万象 [4] 提交 065315cc，在 packages/energy-expert 下运行路线 B 的 PVOD 示例。station00.csv 经排序、去重并截取最后断点后的连续序列，保留 15,802 点（15 分钟间隔，无插值），按时间 6:2:2 切分为训练 9,481 点、验证 3,160 点与测试 3,161 点。模型仅读取过去 7 天纯历史功率（context = 672）滚动预测次日 96 点，不使用未来气象预报。", 10.0, after=3.5, line=1.20)
    para("Agentic Workflow 核心函数 train_validation_test() 严格执行三阶段隔离评测：① 训练集内调参——仅在训练集 9,481 点内划分 91 个内层滚动窗（h = 96, step = 96），执行 num_samples = 3 次自动超参搜索（目标 MAE），锁定 AutoRidge 最优配置（lag = 96，无截距，α = 4.5620），SeasonalNaive 无超参；② 验证集误差选型——冻结超参，在验证集 32 个滚动窗上逐日计算 MAE 并排序选出冠军模型；③ 测试集冻结评估——在训练+验证历史段上重拟合一次后彻底冻结权重，测试集 32 个窗仅随时间滑动更新可见历史输入。数值计算与排名全部由确定性代码完成，LLM 仅负责流程编排与总结报告，不干预排名。", 9.9, after=3.5, line=1.19)
    para("python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv\n--models SeasonalNaive AutoRidge --h 96 --step 96 --context 672\n--season-length 96 --num-samples 3 --top-k 2 --plot --plot-seed 42 --output outputs/q1", 8.5, navy, align=Align.LEFT, line=1.08, after=3.0, face="Consolas")
    note("运行环境：Windows 11，Python 3.12.4（CPU 隔离环境），MLForecast 1.0.2，scikit-learn 1.6.1；搜索种子 0，绘图种子 42，总耗时 78.53 s。")
    head("2.2　验证排名、测试误差与典型窗口曲线")
    rank = pd.read_csv(pv / "q1/ranking.csv")
    table(["模型", "验证排名", "验证 MAE", "测试 MAE", "测试 RMSE"],
          [[r.model, r.validation_rank, f"{r.mae_val:.6f}", f"{r.mae_test:.6f}", f"{r.rmse_test:.6f}"] for r in rank.itertuples()],
          [4.0, 2.8, 3.0, 3.0, 3.6], 9.4, "AutoRidge", pad=1.6)
    para("AutoRidge 在验证集与测试集均排第一，测试 MAE 较昨日重放 SeasonalNaive 下降 6.0%（0.350358 对 0.372719），RMSE 降至 0.697265。表中排除集成行；图 1 展示随机种子 42 抽中的五月代表性测试窗（单窗 MAE 由 0.626 降至 0.339），平稳期线性加权能有效平滑前一日噪声。", 9.9, after=3.0, line=1.19)
    fig(1, "2019-05-13 17:45 起的 96 点预测曲线对比。时间轴沿用原始记录。", 11.4)

    # Chapter 3: Q2 v3 (Pages 5-6) — 5 models x 2x3 = 6 cross scenarios
    q2_dir = pv / "q2_v3"
    c_df = pd.read_csv(q2_dir / "cross_2x3_scenarios.csv")
    m_df = pd.read_csv(q2_dir / "marginal_context.csv")
    q2_meta = json.loads((q2_dir / "summary_q2_v3.json").read_text(encoding="utf-8"))
    wm_all = pd.read_csv(q2_dir / "window_maes_2x3.csv")

    page("第三章　第二题：五方法 × 2×3 交叉场景分析")
    head("3.1　五种方法接入同一工作流与 2×3 交叉场景设计")
    para("针对第一题中纯历史昨日重放（SeasonalNaive）在天气切换时滞后明显的局限，第二题彻底弃用该基准，在同一个 train_validation_test() 流水线内统一接入 5 种方法：3 个基础纯历史模型（RidgeHist 线性回归、Theta 季节分解、LGBMHist 梯度提升树，仅读最近 D 天功率）以及 2 个严格因果的天气融合模型（RidgeNWP、LGBMNWP，额外读取次日已知 7 列 NWP 预报与 D 天历史辐照-功率效率校准，严禁读取未来实测气象 lmd_*）。全部适配器实现框架原生 WindowModel 协议（q1_q2_pvod/nwp_workflow_models.py）。", 10.0)
    para("为系统考察“天气波动幅度”与“历史数据窗口长度”的交互影响，采用 2×3 因子交叉设计并统一预测次日 1 天（h = 96，step = 96，60/20/20 切分）：① 天气变化（2 档）：按训练集 97 个相邻窗预报辐照和差值 D_j = |S_j − S_{j−1}| 的中位数 709.28 为阈值，将测试集 32 窗分为平稳天气（8 窗 / 768 点）与剧烈天气（24 窗 / 2,304 点）；② 输入历史窗口（3 档）：严格截断预测起点前最近的小窗 3 天（288 步）、中窗 6 天（576 步）与大窗 14 天（1,344 步）。两者交叉形成 S1–S6 共 6 个场景，共输出 5×6 = 30 格可比 MAE/RMSE。", 10.0)
    eq(msub("D", "j"), " = |", msub("S", "j"), " − ", msub("S", "j−1"), "|   （训练集相邻窗中位数阈值 = 709.28；全部预测 h = 96）")

    head("3.2　五方法 × 6 交叉场景统一误差矩阵（MAE）")
    model_order = [
        ("RidgeHist", "纯历史·线性"),
        ("Theta", "纯历史·统计"),
        ("LGBMHist", "纯历史·树"),
        ("RidgeNWP", "天气融合·线性"),
        ("LGBMNWP", "天气融合·树"),
    ]

    def fmt4(v: float) -> str:
        from decimal import Decimal, ROUND_HALF_UP
        return str(Decimal(str(v)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))

    rows = []
    for m, mtype in model_order:
        def gc(w, cd):
            return float(c_df[(c_df.weather == w) & (c_df.context_days == cd) & (c_df.model == m)].mae.iloc[0])
        def gm(cd):
            return float(m_df[(m_df.context_days == cd) & (m_df.model == m)].mae.iloc[0])
        rows.append([
            m, mtype,
            fmt4(gc("small", 3)), fmt4(gc("small", 6)), fmt4(gc("small", 14)),
            fmt4(gc("large", 3)), fmt4(gc("large", 6)), fmt4(gc("large", 14)),
            fmt4(gm(6)), fmt4(gm(14)),
        ])
    table(["模型", "类型", "平·3d", "平·6d", "平·14d", "剧·3d", "剧·6d", "剧·14d", "全·6d", "全·14d"],
          rows, [1.8, 2.05, 1.45, 1.45, 1.5, 1.45, 1.45, 1.5, 1.45, 1.5], 8.2, "RidgeNWP", pad=1.8)
    note("注：全部数值均为全天 MAE（相对误差分母为训练峰值 5.125781；RidgeNWP 在 6d/14d 全测相对误差仅 5.03%）。Theta 保留原始未裁剪输出，3d/6d/14d 负值点数依次为 2,400 / 665 / 712。")
    para("交叉矩阵揭示四条清晰规律：① RidgeNWP 在全部 6 个交叉场景中均列第一（平稳 0.1756 → 0.1442 → 0.1517；剧烈 0.3218 → 0.2960 → 0.2933），且中窗 6 天已吃掉主要增益，拉长至 14 天边际收益趋平；② 剧烈天气下单纯扩大历史窗口无法替代天气预报——即使给足 14 天大窗，纯历史最优 Theta（0.3798）仍比 RidgeNWP（0.2933）高 29.5%（后者降 22.8%）；③ Theta 呈现典型的“短窗崩溃 → 大窗逆袭”：3 天小窗因仅 3 个日周期导致季节分解失稳（1.4351 / 1.1974），14 天大窗反超成为纯历史冠军（全测 0.3342）；④ LGBMHist 呈“U 型”过拟合拐点：6 天中窗最优（0.2253 / 0.3852），14 天大窗因训练有效窗减少（95→84）与跨两周气候漂移反而退化至 0.3482 / 0.4479。", 9.9, line=1.22)

    page("第三章（续）　大误差时段剖析与方法适用条件")
    fig(2, "左/中：平稳与剧烈天气下 5 方法随输入窗口（3d/6d/14d）的 MAE 轨迹。右：2019-06-07 骤晴日（中窗 6d）对比。", 16.0)
    head("3.3　双典型大误差窗口剖析（预报准 vs 预报失准）")
    w07_6 = wm_all[(wm_all.context_days == 6) & (wm_all.origin.str.startswith("2019-06-07"))].iloc[0]
    w06_6 = q2_meta["worst_nwp_window"]["6d"]
    w06_14 = q2_meta["worst_nwp_window"]["14d"]
    case_rows = [
        ["2019-06-07（骤晴·6d）", f"{w07_6['nwp_irrad_sum']:.0f} / {w07_6['lmd_irrad_sum']:.0f}",
         f"{w07_6['mae_RidgeHist']:.3f}", f"{w07_6['mae_Theta']:.3f}", f"{w07_6['mae_LGBMHist']:.3f}",
         f"{w07_6['mae_RidgeNWP']:.3f}", f"{w07_6['mae_LGBMNWP']:.3f}"],
        ["2019-06-06（低估·6d）", f"{w06_6['nwp_irrad_sum']:.0f} / {w06_6['lmd_irrad_sum']:.0f}",
         f"{w06_6['mae_RidgeHist']:.3f}", f"{w06_6['mae_Theta']:.3f}", f"{w06_6['mae_LGBMHist']:.3f}",
         f"{w06_6['mae_RidgeNWP']:.3f}", f"{w06_6['mae_LGBMNWP']:.3f}"],
        ["2019-06-06（低估·14d）", f"{w06_14['nwp_irrad_sum']:.0f} / {w06_14['lmd_irrad_sum']:.0f}",
         f"{w06_14['mae_RidgeHist']:.3f}", f"{w06_14['mae_Theta']:.3f}", f"{w06_14['mae_LGBMHist']:.3f}",
         f"{w06_14['mae_RidgeNWP']:.3f}", f"{w06_14['mae_LGBMNWP']:.3f}"],
    ]
    table(["大误差窗口", "预报/实测辐照和", "RidgeHist", "Theta", "LGBMHist", "RidgeNWP", "LGBMNWP"],
          case_rows, [4.2, 2.9, 1.85, 1.35, 1.95, 2.05, 2.1], 8.3, "2019-06-07（骤晴·6d）", pad=1.9)
    para("两个相邻窗口精准刻画了天气融合与纯历史方法的成败边界：① 2019-06-07 为骤晴跃升日，NWP 预报辐照和（29,898）精准捕获了实测跃升（30,463）。6 天中窗下纯历史 RidgeHist / LGBMHist 均滞后至 0.470–0.471（Theta 0.617），而 RidgeNWP 直降 62.4% 至 0.177（14d 下更降至 0.168）；② 反观前一日 2019-06-06，NWP 预报本身系统低估辐照和达 2,117（15,503 对实测 17,620），依赖预报的 RidgeNWP（0.633/0.610）与 LGBMNWP（0.636/0.645）反而明显差于纯历史 RidgeHist（0.399/0.391）与 Theta（0.478/0.439）。", 10.0)
    head("3.4　方法适用条件与向第三题的衔接")
    app_rows = [
        ["RidgeHist（纯历史）", "缺预报的 3–14d 兜底", "小窗 3d 下纯历史最稳（全测 0.3854），平稳天表现稳定"],
        ["Theta（纯历史）", "大窗（≥14d）无预报", "14d 反超成纯历史第一（0.3342），但禁用于 3d 短窗且含负值"],
        ["LGBMHist（纯历史）", "中窗（6d）非线性场景", "6d 纯历史最优（0.3452），14d 易因样本减少过拟合退化"],
        ["RidgeNWP（天气融合）", "有可靠 NWP 全部场景", "6 个交叉场景全胜，6d 为高性价比拐点；预报失准需纠偏"],
        ["LGBMNWP（天气融合）", "多日大窗天气融合", "14d 下紧随冠军（0.166/0.320），对预报误差同样敏感"],
    ]
    table(["方法", "优先适用条件", "核心边界说明"], app_rows, [3.65, 3.45, 9.3], 8.3, "RidgeNWP（天气融合）", pad=1.9)
    para("综上，天气预报决定了剧烈天气下能否突破纯历史误差上限，而输入窗口长度决定了不同模型家族的稳定边界（6d 为性价比拐点）。更重要的是，2019-06-06 说明单一回归无法修正 NWP 自身误差，这直接引出第三题：在给定次日预报后，利用 HMM 从过去 7 天“实测与预报”偏差中过滤隐藏天气状态加以纠偏。", 10.0)


def study_hmm():
    """Four Q3 report pages covering Spectral-Bayes HMM + Masked-OU Wiener, ablations, and delivery."""
    s_old = json.loads((Q3_DIR / Q3_FILES["summary"]).read_text(encoding="utf-8"))
    sbj = json.loads((Q3_DIR / "summary_q3_spectral_bayes.json").read_text(encoding="utf-8"))
    s2 = json.loads((Q3_DIR / "stage2_spectral_bayes_result.json").read_text(encoding="utf-8"))
    tr_path = Q3_DIR / Q3_FILES["transfer"]
    tr = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.exists() else None

    ta_old = s_old["table_a_summary"]
    b1_old = s_old["b1_12d_summary"]
    b2_old = s_old["b2_89d_summary"]
    t175 = sbj["table_175d"]
    b1s = sbj["table_b1_12d"]
    b2s = sbj["table_b2_89d"]
    pw = sbj["pairwise_bootstrap"]
    st_bk = sbj["state_breakdown_175d"]
    st_acc = sbj["state_acc_175d"]
    ha = sbj["full_365d_hmm_audit"]
    rt = s2["runtime_single_thread"]
    dec = s2["dec_by_site"]
    seeds = s2["seeds"]

    # Page 7: Research design, Spectral-Bayes HMM 4-stage architecture, and citations
    page("第四章　第三题：Spectral-Bayes HMM 预测模型")
    head("4.1　研究问题、研究假设与迭代动机")
    para("学生包提供 2025 年 A/B/C 三站（装机 8、15、25 MW）共 105,120 行序列。预测日开始时给出过去 7 天观测 H（672×8，含 lmd_ghi、lmd_temp、nwp_ghi、nwp_temp、power_mw）与次日预报 F（96×5，仅含 nwp_ghi、nwp_temp），一次输出全天 96 个功率预测值。全部诊断、建模与选型均严格限定在 2025-01-01 至 11-29 数据内，不读取 12 月行，且仅依赖纯 CPU 科学计算库（numpy、pandas、scipy、scikit-learn）。", 9.2, after=2.5, line=1.15)
    para("前期诊断表明：① 日均光照滞后 1 天自相关 +0.63 而预报误差仅 +0.05，说明历史增量源自天气隐状态持续性；② 仅依赖低维线性日均特征的两阶段条件 HMM 与上一版 TimeXer-HMM v1 在正午 12–14 点仍分别存在 −1.48% 与 −1.10% 系统性低估，且在多云态误差高达 4.48%–4.50%。据此提出新研究问题：已知次日预报与前 7 天观测时，融合频谱-温光耦合 Bayes 因子判别、昼间掩码 OU/Wiener 平滑与功率空间精确中位数解码的 HMM 能否显著突破线性特征天花板？设立假设 H1：该方案在 1–11 月滚动验证上显著优于官方岭回归（3.2488%）、两阶段 HMM（2.7651%）及 v1 TimeXer-HMM（2.7442%）；假设 H2：频谱 FFT 与非线性 Bayes 因子隐状态融合是主要有效机制，其余辅组件需经消融实验客观检验。", 9.2, after=2.5, line=1.15)
    head("4.2　四阶段模型架构、文献借鉴与独立工作")
    para("本组独立设计并实现单文件原创模型 SpectralBayes_HMM_OUWiener（不引用其他小组作业代码）：① 非对称分位数天文晴空包络：先按滚动 29 天 98.5% 分位初始化，再用高辐照日非对称 pinball 残差拟合季节昼长与晴空峰值，消除昼夜与季节周期漂移。② 频谱-温光耦合 Bayes 因子融合 3 态 HMM：在 Empirical Bayes 收缩的逐站转移矩阵（GaussianMixture，random_state=42）与因果 7 步前向滤波先验上，利用晴空归一化对数透射率与去日温谐波序列提取 31 维气象/频谱耦合特征（含 4 频带 FFT 能量、多尺度差分粗糙度、昼夜温差与日内温光回归斜率/R²），融合二次多项式逻辑回归与 3 种子 MLP（MLP_SEEDS = 11, 29, 47）的后验似然比做贝叶斯更新：", 9.2, after=2.0, line=1.15)
    eq("P(", msub("S", "d"), " | H, F) ∝ ", msub("P", "HMM"), "(", msub("S", "d"), " | H) · ", mdelim([mfrac(["P(", msub("S", "d"), " | F)"], ["P(", msub("S", "d"), ")"])], "[", "]"))
    para("③ 昼间掩码 OU/Wiener 多尺度平滑与状态条件校准：受 Ornstein–Uhlenbeck 指数相关核 [9] 启发，仅在有效日照时隙上施加指数衰减核（ρ ∈ {0.60, 0.85, 0.94}）消除夜间边界污染，并结合状态条件逐时隙温度偏差回归输出三态对数透射率分布。④ 功率空间精确高斯混合中位数解码：采用 5 点 Gauss-Hermite 数值积分 [10] 纳入乘性功率噪声（mult_sd = 0.0280），反解光伏三参数热-光响应二次方程并向量化二分直接求 L1 最优中位数 [3]，夜间强制归零、输出严格裁剪至 [0, capacity_mw]。", 9.2, after=2.5, line=1.15)
    para("文献借鉴与独立工作：核心随机过程底座借鉴 Rabiner (1989) HMM [6]、Koenker & Bassett (1978) L1 中位数 [3]、Uhlenbeck & Ornstein (1930) OU 核 [9] 及 Golub & Welsch (1969) Gauss-Hermite 求积 [10]；上一版迭代里程碑 v1 曾借鉴 TimeXer [7] 与 FiLM [8]。本组独立完成非对称晴空包络、31 维频谱-温光特征与 Bayes 因子融合、昼间掩码多尺度平滑、功率空间混合中位数解码器及全套消融与接口自测。", 9.0, after=2.5, line=1.14)
    table(["模型分层", "核心机制与输入特征", "类型说明"], [
        ["基线与监督学习", "昨日重放；官方岭回归（B1）；仅预报树（B3）；历史+预报树", "无 HMM 对照"],
        ["Q2 迁移 / 早期探索", "AutoRidge / RidgeNWP / LGBMNWP；原始功率入 HMM；4 态 / 卡尔曼", "迁移与失败对照"],
        ["前期 HMM 迭代锚点", "两阶段条件 HMM（4D 天气特征）→ TimeXer-HMM v1（FiLM 门控）", "历史基准版本"],
        ["Spectral-Bayes HMM", "晴空包络 + 31维频谱 Bayes-HMM + 掩码OU + GH中位数解码", "本文最终定稿"],
    ], [3.35, 9.55, 3.5], 8.2, "Spectral-Bayes HMM", pad=1.2)

    # Page 8: Main results table + Q2 transfer + Figure 3 + pairwise attributions
    page("第四章（续）　滚动验证、消融实验与显著性检验")
    head("4.3　1–11 月滚动验证与基线/迭代对照")
    para("采用完全同口径的 1–11 月 7 折扩窗滚动主验证（FOLD_STARTS = [109, 141, 173, 205, 237, 269, 301]，每折评测 25 天，共 175 天 / 525 站日）及第 5 折冻结短窗 B1（12 天）与长窗 B2（89 天），对比官方基线、历史迭代版本、核心消融与第二题直搬模型：", 9.3, after=2.5, line=1.16)
    base_v = ta_old["B1_Ridge"]["nMAE_pct"]
    rows = [
        ["官方岭回归基线", "基线", f"{base_v:.4f}", f"{ta_old['B1_Ridge']['daytime_nMAE_pct']:.4f}", f"{b1_old['B1_Ridge']['nMAE_pct']:.4f}", f"{b2_old['B1_Ridge']['nMAE_pct']:.4f}", "0.0000"],
        ["仅预报树模型", "监督", f"{ta_old['B3_F_Only']['nMAE_pct']:.4f}", f"{ta_old['B3_F_Only']['daytime_nMAE_pct']:.4f}", f"{b1_old['B3_F_Only']['nMAE_pct']:.4f}", f"{b2_old['B3_F_Only']['nMAE_pct']:.4f}", f"{ta_old['B3_F_Only']['nMAE_pct']-base_v:+.4f}"],
        ["历史+预报树", "监督", f"{ta_old['Diag_T_pool']['nMAE_pct']:.4f}", f"{ta_old['Diag_T_pool']['daytime_nMAE_pct']:.4f}", f"{b1_old['Diag_T_pool']['nMAE_pct']:.4f}", f"{b2_old['Diag_T_pool']['nMAE_pct']:.4f}", f"{ta_old['Diag_T_pool']['nMAE_pct']-base_v:+.4f}"],
        ["两阶段条件 HMM", "旧版", f"{t175['M1_TwoStage_CondHMM']['nMAE_pct']:.4f}", f"{t175['M1_TwoStage_CondHMM']['daytime_nMAE_pct']:.4f}", f"{b1s['M1_TwoStage_CondHMM']['nMAE_pct']:.4f}", f"{b2s['M1_TwoStage_CondHMM']['nMAE_pct']:.4f}", f"{t175['M1_TwoStage_CondHMM']['nMAE_pct']-base_v:+.4f}"],
        ["TimeXer-HMM v1", "旧版", f"{t175['TimeXer_HMM_v1']['nMAE_pct']:.4f}", f"{t175['TimeXer_HMM_v1']['daytime_nMAE_pct']:.4f}", f"{b1s['TimeXer_HMM_v1']['nMAE_pct']:.4f}", f"{b2s['TimeXer_HMM_v1']['nMAE_pct']:.4f}", f"{t175['TimeXer_HMM_v1']['nMAE_pct']-base_v:+.4f}"],
        ["去频谱/线性消融", "消融", f"{t175['Abl_LinearNoFFT']['nMAE_pct']:.4f}", f"{t175['Abl_LinearNoFFT']['daytime_nMAE_pct']:.4f}", f"{b1s['Abl_LinearNoFFT']['nMAE_pct']:.4f}", f"{b2s['Abl_LinearNoFFT']['nMAE_pct']:.4f}", f"{t175['Abl_LinearNoFFT']['nMAE_pct']-base_v:+.4f}"],
        ["去温光耦合消融", "消融", f"{t175['Abl_NoCoupling']['nMAE_pct']:.4f}", f"{t175['Abl_NoCoupling']['daytime_nMAE_pct']:.4f}", f"{b1s['Abl_NoCoupling']['nMAE_pct']:.4f}", f"{b2s['Abl_NoCoupling']['nMAE_pct']:.4f}", f"{t175['Abl_NoCoupling']['nMAE_pct']-base_v:+.4f}"],
        ["共享转移消融", "消融", f"{t175['Abl_SharedTrans']['nMAE_pct']:.4f}", f"{t175['Abl_SharedTrans']['daytime_nMAE_pct']:.4f}", f"{b1s['Abl_SharedTrans']['nMAE_pct']:.4f}", f"{b2s['Abl_SharedTrans']['nMAE_pct']:.4f}", f"{t175['Abl_SharedTrans']['nMAE_pct']-base_v:+.4f}"],
        ["Spectral-Bayes HMM", "主方案", f"{t175['Proposed_SpectralBayes']['nMAE_pct']:.4f}", f"{t175['Proposed_SpectralBayes']['daytime_nMAE_pct']:.4f}", f"{b1s['Proposed_SpectralBayes']['nMAE_pct']:.4f}", f"{b2s['Proposed_SpectralBayes']['nMAE_pct']:.4f}", f"{t175['Proposed_SpectralBayes']['nMAE_pct']-base_v:+.4f}"],
    ]
    if tr is not None:
        t7 = tr["table_a_7fold_175d"]
        for key, label in [("AutoRidge_pure", "Q2直搬 AutoRidge"), ("RidgeNWP_Q2", "Q2直搬 RidgeNWP"), ("LGBMNWP_Q2", "Q2直搬 LGBMNWP")]:
            val = t7[key]["nMAE_pct"]
            rows.append([label, "迁移", f"{val:.4f}", "—", "—", "—", f"{val - base_v:+.4f}"])
    table(["模型名称", "角色", "7折主验%", "白天%", "短窗12d%", "长窗89d%", "较岭回归pp"],
          rows, [3.4, 1.2, 2.1, 1.85, 2.0, 2.0, 2.35], 7.8, "Spectral-Bayes HMM", pad=0.9)
    para("结果分析：Spectral-Bayes HMM 主验证降至 2.3973%（白天 4.5570%、短窗 2.4246%、长窗 1.9735%），较官方岭回归净降 0.8515 pp（−26.2%），较 TimeXer-HMM v1 与两阶段 HMM 均 7/7 折全胜；第二题直搬 RidgeNWP / LGBMNWP（3.34%/3.38%）因缺晴空去周期与隐状态过滤而明显落后。", 8.9, after=2.5, line=1.15)
    fig(3, "左：1–11 月滚动主验证阶梯（含夜间）；右：7 日块自助法 95% 置信区间森林图。", 13.8)
    head("4.4　核心配对检验（7 日块自助法，2,000 次重采样）")
    pair_labels = [
        ("Proposed_SpectralBayes - M1_TwoStage_CondHMM", "SB-HMM − 两阶段 HMM", "7/7 全胜，H1 强支持"),
        ("Proposed_SpectralBayes - TimeXer_HMM_v1", "SB-HMM − TimeXer-HMM v1", "7/7 全胜，全面超越 v1"),
        ("Proposed_SpectralBayes - Abl_LinearNoFFT", "SB-HMM − 去频谱/线性", "显著有效，H2 主增益来源"),
        ("Proposed_SpectralBayes - Abl_NoPwrGH", "SB-HMM − 去乘性 GH 积分", "175d 跨 0，稳健微优"),
        ("Proposed_SpectralBayes - Abl_SharedTrans", "SB-HMM − 共享转移矩阵", "175d 跨 0，B2 长窗占优"),
    ]
    prows = []
    for k, lbl, verdict in pair_labels:
        r = pw[k]
        prows.append([lbl, f"{r['mean_diff_pp']:+.4f}", f"[{r['ci95_lo_pp']:+.4f}, {r['ci95_hi_pp']:+.4f}]", f"{r['fold_wins_of_7']}/7", verdict])
    table(["配对（前者 − 后者）", "主验证pp", "95% 置信区间", "胜折", "统计判断"], prows,
          [4.7, 1.75, 3.65, 1.15, 5.15], 7.9, "SB-HMM − 去频谱/线性", pad=0.9)
    note("注：如实报告次要消融 Abl_NoCoupling（+0.0042 pp，CI [−0.0261, +0.0375]）在 175d 整体跨 0，但其在 B1 短窗恶化至 2.4933%（+0.0687 pp）；Abl_SharedTrans 在 B2 长窗恶化至 1.9828%。")

    # Page 9: Figure 4 + mechanism, failure/degraded controls & Dec check
    page("第四章（续）　机制拆解、消融分析与 12 月自测")
    fig(4, "全年 365 天池化转移矩阵 T_pool、7 折逐折误差对比、分天气状态增益及原版 run.py 12 月自测。", 15.5)
    head("4.5　状态增益机理、失败对照与适用范围")
    ov, cl, sn = st_bk["overcast"], st_bk["cloudy"], st_bk["sunny"]
    noon_old = t175["M1_TwoStage_CondHMM"]["noon_12_14_bias_pct"]
    noon_sb = t175["Proposed_SpectralBayes"]["noon_12_14_bias_pct"]
    narrow_pct = (abs(noon_old) - abs(noon_sb)) / abs(noon_old) * 100.0
    para(f"① 隐状态判别与全态增益：525 站日样本外隐状态准确率达 {st_acc['Proposed_SpectralBayes']*100:.1f}%（去频谱/线性后降至 {st_acc['Abl_LinearNoFFT']*100:.1f}%）。按三类天气拆分，Spectral-Bayes 较两阶段 HMM 在阴天（n={ov['n_site_days']}）、多云（n={cl['n_site_days']}）与晴朗（n={sn['n_site_days']}）全部大幅下降（分别为 {ov['diff_vs_two_stage_pp']:+.4f} / {cl['diff_vs_two_stage_pp']:+.4f} / {sn['diff_vs_two_stage_pp']:+.4f} pp），正午 12–14 时系统性低估由 {noon_old:.4f}% 收窄至 {noon_sb:.4f}%（改善 {narrow_pct:.1f}%）。② 关键消融与失败对照：去除 FFT 频谱与非线性 Bayes 因子后，175 天误差反弹 +0.1086 pp 至 2.5058%（6/7 折落后，CI 严格大于 0）；前期失败尝试中，原始功率直接入 HMM 发射恶化至 2.7844%、4 态 HMM 退化至 2.7859%、连续卡尔曼滤波仅达 2.9983%，均验证了“物理底座 + 气象频谱 Bayes 因子 3 态 HMM”设计的合理性。", 9.4, after=3.0, line=1.18)
    t_trade = [
        [f"阴天（{ov['n_site_days']} 站日）", f"{ov['two_stage_nMAE_pct']:.4f}%", f"{ov['spectral_bayes_nMAE_pct']:.4f}%", f"{ov['diff_vs_two_stage_pp']:+.4f}", "频谱特征区分低辐照噪声"],
        [f"多云（{cl['n_site_days']} 站日）", f"{cl['two_stage_nMAE_pct']:.4f}%", f"{cl['spectral_bayes_nMAE_pct']:.4f}%", f"{cl['diff_vs_two_stage_pp']:+.4f}", "OU 核与状态判别协同降噪"],
        [f"晴朗（{sn['n_site_days']} 站日）", f"{sn['two_stage_nMAE_pct']:.4f}%", f"{sn['spectral_bayes_nMAE_pct']:.4f}%", f"{sn['diff_vs_two_stage_pp']:+.4f}", "非对称晴空包络修复峰值低估"],
        ["12–14 时正午偏置", f"{noon_old:.4f}%", f"{noon_sb:.4f}%", f"{noon_sb - noon_old:+.4f}", f"低估幅度收窄 {narrow_pct:.1f}%"],
    ]
    table(["切片维度", "两阶段 HMM", "Spectral-Bayes", "差值 pp", "机理分析"], t_trade, [3.2, 2.55, 2.75, 2.05, 5.85], 8.2, "晴朗（165 站日）", pad=1.5)
    head("4.6　原版 run.py 本地 12 月自测（12 例，非正式盲测）")
    nv_all = s2["dec_overall_naive_pct"]
    sv_all = s2["dec_overall_solution_pct"]
    drop_dec = (nv_all - sv_all) / nv_all * 100.0
    para(f"按学生包 README.md 实现 Wanxiang_PV_Student/solution.py（全部盲测样本共用同一套 Spectral-Bayes HMM 算法，未改 run.py）。单线程验证输出：SeasonalNaive validation nMAE = {nv_all:.4f}%，solution validation nMAE = {sv_all:.4f}%（较朴素基线降 {drop_dec:.1f}%；默认多线程 python run.py 为 1.3842%，差异 0.0072 pp 源于 BLAS 浮点归约顺序）；分站 A 站 {dec['A']['solution_nMAE_pct']:.4f}%（基准 {dec['A']['naive_nMAE_pct']:.4f}%）、B 站 {dec['B']['solution_nMAE_pct']:.4f}%（{dec['B']['naive_nMAE_pct']:.4f}%）、C 站 {dec['C']['solution_nMAE_pct']:.4f}%（{dec['C']['naive_nMAE_pct']:.4f}%）。单日最大正偏出现在 C02（12-15，+3.2932%）。", 9.3, after=2.0, line=1.18)

    # Page 10: Consistency, random seeds, runtime & per-case checks
    page("第四章（续）　工程校验、随机种子与 12 例明细")
    head("4.7　防泄漏检验、随机种子与数值健康检查")
    aud_rows = [
        ["数据时间边界", "建模与主验证严格使用 1–11 月数据（截止 2025-11-29 23:45），不读取 12 月任何行"],
        ["固定随机种子", f"GaussianMixture random_state={seeds['gmm_random_state']}；MLPClassifier 集成种子 MLP_SEEDS={tuple(seeds['mlp_seeds'])}（完全可复现）"],
        ["HMM 数值健康", f"全年三态占比 {[round(v,3) for v in ha['state_proportions']]}，池化停留率 {[round(v,3) for v in ha['t_pool_diag']]}，最小特征值 {s2['full_365_t_pool_min_eig_abs']:.4f}，条件数 {s2['full_365_t_pool_cond']:.1f}，mult_sd={ha['mult_sd']:.4f}"],
        ["光照单调性", f"全年 3 站 21 点 GHI 网格（0–1000 W/m²，25℃）单调性违背数：{s2['mono_violations_21grid']}（零违背）"],
        ["夜间置零与越界", f"36 例模拟盲测负值违背 {s2['neg_violations']}，超装机违背 {s2['bound_violations']}，夜间非零违背 {s2['night_violations']}"],
        ["防未来泄漏测试", f"向 history 末尾注入假未来实测行后重跑，最大预测差严格 {s2['future_leak_max_diff_mw']:.1f} MW"],
        ["乱序输入还原", f"随机打乱 forecast 96 行顺序后预测再按原始行序对齐，最大差严格 {s2['forecast_shuffle_max_diff_mw']:.1f} MW"],
    ]
    table(["检查项目", "实测结果"], aud_rows, [3.6, 12.8], 8.4, pad=1.5)

    head("4.8　全年 365 天接口运行效率与环境要求")
    eng_rows = [
        ["算法模块", "Wanxiang_PV_Student/solution.py（SpectralBayes_HMM_OUWiener，单文件独立实现）"],
        ["受保护原件", "run.py 与 train.csv 保持原版未改动；仓库不含 train.csv 及外部小组代码"],
        ["单线程总耗时", f"全年拟合 {rt['full_365_fit_s']:.2f} s + 36 次预测 {rt['full_36_pred_s']:.2f} s = {rt['full_total_s']:.2f} s；pickle 模型体积 {rt['pickle_bytes']:,} 字节"],
        ["接口与离线合规", "严格读取 5 列 forecast 与 8 列 history；无 read_csv、无联网、零磁盘写入、不修改输入"],
        ["依赖库清单", "Python 3.12.4（纯 CPU）：numpy 1.26.4、pandas 2.2.2、scipy 1.13.1、scikit-learn 1.4.2"],
    ]
    table(["验收维度", "实测指标"], eng_rows, [3.6, 12.8], 8.4, pad=1.5)

    head("4.9　12 月本地自测逐例明细（12 例）")
    all_cases = [c for st in ("A", "B", "C") for c in dec[st]["cases"]]
    crows = [[c["case_id"], c["date"][5:], f"{c['naive_nMAE_pct']:.4f}", f"{c['solution_nMAE_pct']:.4f}", f"{c['solution_bias_pct']:+.4f}"] for c in all_cases]
    compact = [[*crows[i], *crows[i + 6]] for i in range(6)]
    table(["例", "日期", "Naive", "SB-HMM%", "偏差%", "例", "日期", "Naive", "SB-HMM%", "偏差%"],
          compact, [1.1, 1.3, 1.5, 1.65, 1.65, 1.1, 1.3, 1.5, 1.65, 1.65], 8.0, pad=1.3)
    para("说明：12 月开发切分仅含 4 个预测日、12 个已知样本，不作为选型依据或正式盲测成绩；教师端离线盲测将在未见的后续时间段上运行同一套 fit/predict 接口并按三站等权 nMAE 评分。", 9.2, after=2, line=1.18)


def summary_final():
    page("第五章　总结与参考文献")
    head("5.1　主要研究结论")
    para("1. 第一题（Agentic Workflow 基线复现）：在 PVOD station00.csv 上复现了 train_validation_test() 的三阶段滚动流程（训练集内 91 窗调参、验证集 32 窗按 MAE 选型、测试集 32 窗冻结评估）。AutoRidge 在验证与测试集均排第一，测试 MAE 0.350358，较 SeasonalNaive 降低 6.0%，RMSE 降至 0.697265。", 9.8, after=3.5, line=1.20)
    para("2. 第二题（五方法 × 2×3 交叉场景）：在同一工作流内将天气变化（平稳/剧烈）与输入窗口（3天/6天/14天）交叉为 6 个场景对比 5 种方法（均预测次日 96 步）。RidgeNWP 六格全胜，6 天中窗即吃掉主要增益，剧烈天 14d 较纯历史降 22.8%；Theta 呈短窗崩溃、14d 逆袭，LGBMHist 呈 U 型（6d 最优、14d 退化）。双典型日表明已知预报可大幅降低剧烈天误差，但预报失准时仍需结合历史隐状态纠偏。", 9.8, after=3.5, line=1.20)
    para("3. 第三题（Spectral-Bayes HMM + Masked-OU Wiener）：融合非对称分位数晴空包络、31 维频谱/温光耦合 Bayes 因子 3 态 HMM（固定种子 42 及 11/29/47）、昼间掩码 OU 核平滑与 5 点 Gauss-Hermite 功率空间混合中位数解码。1–11 月 7 折主验证（175 天）降至 2.3973%，较官方岭回归（3.2488%）降 0.8515 pp（−26.2%），7/7 折全胜两阶段条件 HMM（2.7651%，−0.3678 pp）与 TimeXer-HMM v1（2.7442%，−0.3470 pp，95% CI [−0.4682, −0.2214]）；核心消融去频谱/线性后恶化至 2.5058%（6/7 折落后），H1 与 H2 均获支持。12 月本地自测降至 1.3842%（−44.0%），防泄漏与乱序还原严格 0.0 MW。", 9.8, after=3.5, line=1.20)
    head("5.2　局限性与后续改进方向")
    para("① 次要消融边界：去除温光耦合（−0.0042 pp）、共享转移（−0.0029 pp）与去乘性 GH 积分（+0.0002 pp）三项辅消融在 175 天整体置信区间跨 0，仅在短/长窗副表体现稳健倾向。② 预报系统性误差风险：12-15 C02 单日正偏 +3.29%，且 12 月 12 例开发样本不能代表完整冬季分布。③ 后续方向：引入多站多年数据验证特征缩放与跨站转移共享，结合集合 NWP 概率区间与逆变器限发物理约束做精细校准。", 9.7, after=3.0, line=1.18)
    para("复现入口：q1_q2_pvod/run_q2_v3_2x3.py（Q2）；q3_hmm/eval_q3_spectral_bayes.py、verify_spectral_bayes_solution.py、eval_q2_transfer.py（Q3）；report/make_fig3_fig4_spectral_bayes.py、build_report.py（图表报告）；Wanxiang_PV_Student/run.py（接口自测）。完整命令与种子见 README.md。", 9.2, muted, after=4, line=1.16, align=Align.LEFT)
    head("参考文献")
    refs = [
        "Antonanzas J, Osorio N, Escobar R, Urraca R, Martinez-de-Pison F J, Antonanzas-Torres F. Review of photovoltaic power forecasting. Solar Energy, 2016, 136: 78–111. DOI: 10.1016/j.solener.2016.06.069.",
        "Hyndman R J, Athanasopoulos G. Forecasting: Principles and Practice. 3rd ed. Melbourne: OTexts, 2021. Section 5.2, Some simple forecasting methods.",
        "Koenker R, Bassett G Jr. Regression Quantiles. Econometrica, 1978, 46(1): 33–50. DOI: 10.2307/1913643.",
        "Shenzhen Loop Area Institute. Mingyue Wanxiang: Renewable Energy Forecasting Agent from Model Selection to Long-Term Operation. GitHub, 2026. https://github.com/SLAI-wanxiang-automl/Wanxiang. Commit 065315cc5542dcdc6963332a47c5f21e691dbae8.",
        "Ke G, Meng Q, Finley T, Wang T, Chen W, Ma W, Ye Q, Liu T Y. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems 30, 2017.",
        "Rabiner L R. A tutorial on hidden Markov models and selected applications in speech recognition. Proceedings of the IEEE, 1989, 77(2): 257–286. DOI: 10.1109/5.18626.",
        "Wang Y, Wu H, Dong J, Qin G, Zhang H, Liu Y, Qiu Y, Wang J, Long M. TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables. Advances in Neural Information Processing Systems (NeurIPS), 2024.",
        "Perez E, Strub F, de Vries H, Dumoulin V, Courville A. FiLM: Visual Reasoning with a General Conditioning Layer. Proceedings of the AAAI Conference on Artificial Intelligence, 2018.",
        "Uhlenbeck G E, Ornstein L S. On the Theory of the Brownian Motion. Physical Review, 1930, 36(5): 823–841. DOI: 10.1103/PhysRev.36.823.",
        "Golub G H, Welsch J H. Calculation of Gauss Quadrature Rules. Mathematics of Computation, 1969, 23(106): 221–230. DOI: 10.1090/S0025-5718-69-99647-1.",
    ]
    for i, r in enumerate(refs, 1):
        para(f"[{i}]  {r}", 8.8, align=Align.LEFT, line=1.10, after=2.2)


def render():
    import win32com.client
    import pymupdf
    pdf = target.with_suffix(".pdf")
    preview = OUT / "page_previews"
    preview.mkdir(exist_ok=True)
    tmp = ROOT / "_report_render_tmp"
    tmp.mkdir(exist_ok=True)
    copy = tmp / "report.docx"
    shutil.copyfile(target, copy)
    app = win32com.client.DispatchEx("Kwps.Application")
    opened = app.Documents.Open(str(copy), ReadOnly=True)
    try:
        opened.ExportAsFixedFormat(str(tmp / "report.pdf"), 17)
    finally:
        opened.Close(False)
        try:
            app.Quit()
        except Exception:
            pass
    shutil.copyfile(tmp / "report.pdf", pdf)
    with pymupdf.open(pdf) as pages:
        print("Pages:", len(pages))
        for i, p in enumerate(pages, 1):
            print("Rendered page", i)
            p.get_pixmap(dpi=150).save(str(preview / f"page_{i:02d}.png"))
        assert len(pages) == 11, f"Expected 11 pages, got {len(pages)}. Check pagination."


if __name__ == "__main__":
    cover()
    intro()
    pvod()
    study_hmm()
    summary_final()
    doc.core_properties.author = "随机过程课程小组"
    doc.core_properties.last_modified_by = "随机过程课程小组"
    doc.core_properties.title = target.stem
    doc.save(target)
    if "--docx-only" not in sys.argv:
        render()
