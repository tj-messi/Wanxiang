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
from omml_utils import omath, msub, mfrac, mnary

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
        ["第四章　第三题：三态 HMM 自主建模与接口实现", 7],
        ["第五章　总结与参考文献", 11],
    ], [13, 3], 10.5)
    head("小组信息")
    table(["项目", "内容"], [
        ["小组 GitHub 账号", team["github"]],
        ["Fork 仓库地址", team["fork"]],
        ["小组成员与学号", team["members"]],
        ["具体分工", team["contribution"]],
        ["汇报日期", team["date"]],
    ], [4.5, 12], 10.0)
    head("摘要")
    para("本报告围绕光伏电站次日功率预测开展三项递进实验。第一题按明月·万象路线 B 复现 SeasonalNaive 与 AutoRidge 的 Agentic Workflow 三阶段滚动评测（训练集内调参、验证集误差选型、测试集冻结评估），AutoRidge 测试 MAE 为 0.350358，较昨日重放降低 6.0%。", 10.5)
    para("第二题弃用昨日重放，在同一流水线内运行 3 个纯历史模型（RidgeHist、Theta、LGBMHist）与 2 个天气融合模型（RidgeNWP、LGBMNWP），按天气变化（平稳/剧烈）与输入窗口（小窗 3 天 / 中窗 6 天 / 大窗 14 天）交叉出 6 个场景（统一预测次日 96 步）：RidgeNWP 六格全胜（6 天中窗即吃掉主要增益，剧烈天 14d 较纯历史降 22.8%）；Theta 呈短窗崩溃（1.20–1.44）、14d 逆袭成纯历史第一；LGBMHist 在 6d 最优而 14d 过拟合退化；双典型日剖析显示“预报准时纯历史严重滞后”与“预报低估时天气模型受牵连”。", 10.4)
    para("第三题在 1–11 月数据上充分利用全部天气输入（实测与预报的辐照和温度），构建三参数物理映射、晴空包络去周期与标准化三态共享 HMM 前向滤波及单参数平滑方案。7 折扩窗主验证（175 天）nMAE 达 2.7651%，7/7 折胜岭回归基线（3.2488%）、仅预报树（2.9977%）及直接迁移的第二题模型 RidgeNWP/LGBMNWP（3.3399%/3.3815%），验证两条研究假设均获支持；12 月 4 日 12 例本地自测为 1.9778%（单线程耗时 11.07 s），正式冬季盲测泛化仍待独立数据检验。", 10.5)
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
    """Four Q3 report pages covering weather-informed 3-state HMM, Q2 transfer cross-check, and delivery."""
    s = json.loads((Q3_DIR / Q3_FILES["summary"]).read_text(encoding="utf-8"))
    lock = json.loads((Q3_DIR / Q3_FILES["lock"]).read_text(encoding="utf-8"))
    b_def = json.loads((Q3_DIR / Q3_FILES["b_def"]).read_text(encoding="utf-8"))
    b_sgl = json.loads((Q3_DIR / Q3_FILES["b_sgl"]).read_text(encoding="utf-8"))
    res = json.loads((Q3_DIR / Q3_FILES["result"]).read_text(encoding="utf-8"))
    tr_path = Q3_DIR / Q3_FILES["transfer"]
    tr = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.exists() else None

    ta = s["table_a_summary"]
    b1 = s["b1_12d_summary"]
    b2 = s["b2_89d_summary"]
    dec = res["december_public_check"]
    pa = s["pairwise_attributions"]

    # Page 7: Research design, weather utilization, HMM model, and literature
    page("第四章　第三题：三态 HMM 自主建模与算法设计")
    head("4.1　研究问题、研究假设与 1–11 月数据分析")
    para("学生包提供 2025 年 A/B/C 三站（装机 8、15、25 MW）共 105,120 行序列。预测日开始时给出过去 7 天观测 H（672×8，含 lmd_ghi、lmd_temp、nwp_ghi、nwp_temp、power_mw）与次日预报 F（96×5，仅含 nwp_ghi、nwp_temp），一次输出全天 96 个功率预测值。全部诊断与选型仅使用 2025-01-01 至 11-29 数据，不读取 12 月行，且仅依赖纯 CPU 科学计算库（numpy、pandas、scipy、sklearn）。", 9.9)
    para("结合第二题发现提出可检验的研究问题：已知次日天气预报后，过去 7 天观测能否借天气隐状态持续性进一步降低预测误差？相应提出两条研究假设——H1：一阶天气持续性使三态 HMM 优于仅预报模型；H2：离散三态切换优于连续高斯模型（卡尔曼滤波）及更细的 4/5 态划分。1–11 月探索分析揭示三条关键规律：① 三参数光照-温度物理映射在实测气象下均值 nMAE 仅 0.3066%（R² = 0.9988），与 5/7 参数持平；② 扣除日均后的日内波形偏离相关 r = +0.417，存在线性平滑空间；③ 二阶转移检验 G² = 11.45（p = 0.491）支持一阶三态共享 HMM，且控制次日全部预报后昨日归一化光照偏相关仍达 +0.390。", 9.9)
    head("4.2　天气信息充分利用与三态共享 HMM 推理流程")
    para("本方案充分利用接口提供的全部天气变量（过去 7 天实测与预报的辐照和温度，以及次日预报辐照和温度），贯穿三个核心环节：① 物理功率映射——用实测 lmd_ghi、lmd_temp 拟合带单调性校验的三参数公式（含线性项、温度衰减项 g(T−25) 与二次项 g²），预测时代入纠偏辐照与预报温度；② 天文晴空包络去周期——结合 nwp_ghi > 0 日出日落边沿与 lmd_ghi 的 0.95 分位数拟合站级晴空曲线 G_clear；③ 4 维三态共享一阶 HMM——构造日级特征 D4 = [k_day_lmd, ramp_lmd_norm, k_day_nwp, ramp_nwp_norm]，先做折内 z-score 标准化（消除百倍方差差避免正则压扁波动特征），再经 30 轮共享转移 EM [6] 估计参数，推理时仅用 7 步前向滤波结合次日 2 维预报似然反算混合高斯条件中位数 k_bayes_med [3]，并按单参数权重 α_global 在缩放与平滑曲线间混合。", 9.8)
    eq(msub("Ĝ", "blend"), "(t) = α·", msub("G", "scale"), "(t) + (1 − α)·", msub("G", "smooth"), "(t),   P̂(t) = ", msub("P", "phys,3p"), "(", msub("Ĝ", "blend"), ", T_nwp)")
    para("文献借鉴与本组独立工作：HMM 前向滤波与 EM 借鉴 Rabiner (1989) [6]，光伏物理映射借鉴 Antonanzas et al. (2016) [1]，L1 中位数最优性借鉴 Koenker & Bassett (1978) [3]；本组独立完成 1–11 月数据分析、折内标准化共享 EM、混合后验中位数与单参数平滑推导及全部代码实现。", 9.8)
    table(["模型分层", "核心机制与输入特征", "类型说明"], [
        ["基线与消融", "昨日重放；官方岭回归（B1）；纯物理映射（B2）；仅预报树（B3）", "无历史 / 零 HMM"],
        ["第二题直搬对照", "AutoRidge（纯历史）；RidgeNWP / LGBMNWP（直接复用 Q2 特征）", "无晴空去周期 / 无滤波"],
        ["本文主方案（A2）", "三态 HMM（无平滑 A1 / 全局平滑 A2 / 3 档平滑 A3）", "纯生成式，零树模型"],
        ["融合对照（A4）", "0.5 × A2 + 0.5 × 历史+预报树（Diag_T_pool）", "分析早期树拖累退化"],
    ], [3.0, 9.6, 3.8], 8.7, "本文主方案（A2）", pad=2.0)

    # Page 8: Main results table + Q2 transfer + Figure 3 + pairwise attributions
    page("第四章（续）　滚动验证、Q2 直搬对照与消融分析")
    head("4.3　1–11 月滚动验证与第二题模型直搬对照")
    para("表 A 为 1–11 月 7 折扩窗滚动主验证（2025-04-20 起每 32 天一折、评测 25 日，共 175 日 / 525 例）；短窗冻结 B1（12 日）与长窗冻结 B2（89 日）复用第 5 折单次冻结模型。下表同时列出第二题模型直接迁移到第三题的同口径成绩（脚本 eval_q2_transfer.py，核验 B0_Naive = 4.6285% 四位小数完全一致）。", 9.6)
    rows = []
    show_models = [
        ("B1_Ridge", "岭回归基线", "基线"),
        ("B2_PhysOnly", "纯物理映射", "消融"),
        ("B3_F_Only", "仅预报树模型", "监督"),
        ("Diag_T_pool", "历史+预报树", "监督"),
        ("A1", "三态 HMM(无平滑)", "消融"),
        ("A2", "三态 HMM(锁定)", "主方案"),
        ("A3", "三态 HMM(3档)", "对照"),
        ("A4", "HMM+树融合", "退化"),
    ]
    for m, label, role in show_models:
        rows.append([
            label, role,
            f"{ta[m]['nMAE_pct']:.4f}",
            f"{ta[m]['daytime_nMAE_pct']:.4f}",
            f"{b1[m]['nMAE_pct']:.4f}",
            f"{b2[m]['nMAE_pct']:.4f}",
            f"{ta[m]['nMAE_pct'] - ta['B1_Ridge']['nMAE_pct']:+.4f}",
        ])
    if tr is not None:
        t7 = tr["table_a_7fold_175d"]
        for key, label, role in [
            ("AutoRidge_pure", "Q2直搬 AutoRidge", "迁移"),
            ("RidgeNWP_Q2", "Q2直搬 RidgeNWP", "迁移"),
            ("LGBMNWP_Q2", "Q2直搬 LGBMNWP", "迁移"),
        ]:
            val = t7[key]["nMAE_pct"]
            rows.append([label, role, f"{val:.4f}", "—", "—", "—", f"{val - ta['B1_Ridge']['nMAE_pct']:+.4f}"])
    table(["模型名称", "角色", "7折主验证%", "白天%", "短窗12d%", "长窗89d%", "较岭回归pp"],
          rows, [3.35, 1.35, 2.2, 1.9, 2.0, 2.0, 2.3], 8.1, "三态 HMM(锁定)", pad=1.0)
    if tr is not None:
        para("串联发现：第二题纯历史 AutoRidge 直搬后达 4.9073%（不及昨日重放 4.6285%），带天气预报的 RidgeNWP 与 LGBMNWP 分别只到 3.3399% 与 3.3815%，比三态 HMM（2.7651%）高 0.57–0.62 pp。原因在于其缺少晴空包络去季节化（春夏交界 F1–F3 误差高达 3.73%–4.58%），且未从过去 7 天“预报 vs 实测”辐照偏差中过滤隐藏天气状态。12 月 12 例冬季小样本上 LGBMNWP 为 1.5298%（RidgeNWP 2.1846%，AutoRidge 3.2775%），因训练集已涵盖冬季低辐照且样本仅 4 天，不代表跨全年泛化。", 9.0, after=3, line=1.18)
    fig(3, "左：1–11 月滚动验证与冻结回测 nMAE（含夜间）；右：配对差值与 95% 块自助置信区间。", 13.8)
    head("4.4　关键消融配对归因（7 日块自助法）")
    prows = []
    verdicts = {
        "A2 - A1": "62.75% 来自第 4 折；秋窗持平",
        "A2 - Diag_Alpha05": "显著优于固定 α = 0.5",
        "A3 - A2": "区间跨 0，无显著优势",
        "A3 - Diag_StateWiener": "区间跨 0，无显著优势",
        "A5 - Diag_Blend_A1_TL": "融合内保留微弱增益",
        "A6 - A5": "区间跨 0，无显著优势",
        "A5 - Diag_T_pool": "主验证与长窗优；短窗偏弱",
    }
    for r in pa:
        prows.append([
            r["pair"],
            f"{r['table_a_diff_pp']:+.4f}",
            f"[{r['pct_ci95_lo_pp']:+.4f}, {r['pct_ci95_hi_pp']:+.4f}]",
            f"{r['b1_12d_diff_pp']:+.4f} / {r['b2_89d_diff_pp']:+.4f}",
            f"{r['fold_wins_of_7']}/7",
            verdicts[r["pair"]],
        ])
    table(["配对（前者 − 后者）", "主验证pp", "95% 置信区间", "12d / 89d pp", "胜折", "统计判断"], prows,
          [3.55, 1.7, 3.25, 2.65, 1.1, 4.15], 7.9, "A2 - A1", pad=0.9)
    note("假设 H1 获支持：三态 HMM 7/7 折胜岭回归基线（−0.4837 pp，相对降 14.9%）与仅预报树模型（−0.2326 pp）。主验证结果仅作内部选型，不替代正式冬季盲测。")

    # Page 9: Figure 4 + H2 verification & A4 degradation + Dec check
    page("第四章（续）　假设 H2 检验、退化案例与适用范围")
    fig(4, "全年 365 天 HMM 转移矩阵、F1–F7 逐折曲线、12 月本地自测、权重 α 跨季轨迹及秋末月度偏差。", 15.8)
    head("4.5　假设 H2 检验、平滑集中性与融合退化案例")
    para("① 假设 H2 获支持：对照实验表明，将三态 HMM 替换为连续高斯模型——线性卡尔曼滤波（3.00%）、logit 卡尔曼（3.01%）、3 时段卡尔曼（3.0052%）与 L1 样条平滑（2.9758%）——误差分别上升 0.21–0.24 pp；加密至 4/5 态 HMM（2.79%/2.83%）亦因过度切分变差，印证数据更符合“阴/多云/晴”三态离散跳跃。② 平滑增益与季节变化：A2 较无平滑 A1 净降 0.0128 pp，但 62.75% 来自 8 月第 4 折，秋季长窗持平；平滑权重 α 由 F1–F2（0.90）滑至 F6（0.60），补入 11–12 月后回升至 0.75–0.85，提示跨季迁移需关注季节差异。③ 融合退化案例：A4（HMM+树各半）在短/长副表数值略低，但在 175 天主验证上反升 0.0156 pp——早期样本较少时，树模型将 25 MW 大站 C 站拉高 0.0802 pp，秋末负偏也更大，故保留纯三态 HMM。", 9.8)
    f_a2 = s["fold_scores_nMAE_pct"]
    t_trade = [
        ["表 A（175 日）", f"{ta['A2']['nMAE_pct']:.4f}", f"{ta['A4']['nMAE_pct']:.4f}", f"{ta['A4']['nMAE_pct']-ta['A2']['nMAE_pct']:+.4f}", "纯 HMM 优（C 站显著）"],
        ["F1 / F5 / F7", f"{f_a2['F1']['A2']:.3f} / {f_a2['F5']['A2']:.3f} / {f_a2['F7']['A2']:.3f}",
         f"{f_a2['F1']['A4']:.3f} / {f_a2['F5']['A4']:.3f} / {f_a2['F7']['A4']:.3f}", "−0.108/−0.073/−0.036", "融合在单折占优"],
        ["短窗12d / 长窗89d", f"{b1['A2']['nMAE_pct']:.4f} / {b2['A2']['nMAE_pct']:.4f}",
         f"{b1['A4']['nMAE_pct']:.4f} / {b2['A4']['nMAE_pct']:.4f}", "−0.1731 / −0.0255", "副表略低，不事后改选"],
        ["10–11 月偏差 %", "−0.3004", "−0.4235", "−0.1231", "纯 HMM 秋末负偏更小"],
    ]
    table(["评估切片", "三态 HMM", "HMM+树融合", "差值 pp", "权衡分析"], t_trade, [2.9, 2.9, 2.9, 3.8, 3.9], 8.4, "表 A（175 日）", pad=1.8)
    head("4.6　原版 run.py 本地 12 月自测（12 例，非正式盲测）")
    ss = dec["site_summary"]
    para(f"按学生包 README.md 实现 Wanxiang_PV_Student/solution.py（全部盲测样本共用同一套算法，未改 run.py）。运行原版 run.py 输出：SeasonalNaive validation nMAE = 2.4727%，solution validation nMAE = {dec['solution_mean_nMAE_pct']:.4f}%（相对降 20.0%）；分站 A 站 {ss['A']['solution_nMAE_pct']:.4f}%（基准 {ss['A']['naive_nMAE_pct']:.4f}%）、B 站 {ss['B']['solution_nMAE_pct']:.4f}%（{ss['B']['naive_nMAE_pct']:.4f}%）、C 站 {ss['C']['solution_nMAE_pct']:.4f}%（{ss['C']['naive_nMAE_pct']:.4f}%）。主要误差集中在 12-07 的 B/C 站正偏（+4.58% / +5.15%）。该 12 例样本较少且已提前可见，仅作工程跑通检查，完整冬季表现仍待独立盲测。", 9.7)

    # Page 10: Consistency, runtime & per-case checks
    page("第四章（续）　一致性验证、运行效率与接口合规")
    head("4.7　防泄漏检验与模型数值健康检查")
    ha = b_def["hmm_audit"]
    aud_rows = [
        ["数据时间边界", "建模与主验证仅使用 1–11 月数据（截止 2025-11-29 23:45），不读取 12 月任何行"],
        ["HMM 数值健康", f"7/7 折及全年均达标；态占比 {[round(v,3) for v in ha['overall_share']]}，最小特征值 {ha['raw_min_eig']:.5f}，条件数 {ha['raw_max_cond']:.1f}"],
        ["光照单调性", "21/21 折站组及全年 3 站初始违背 0、最终违背 0（最小偏导 ≥ 0.610）"],
        ["夜间置零约束", "表 A 23,885 / 短窗 1,843 / 长窗 13,683 个夜间槽严格输出 0.0 MW，零越界裁剪"],
        ["防未来泄漏测试", "篡改目标日实测 lmd_ghi、lmd_temp、power_mw 后重跑，三站最大预测差严格 0.0 MW"],
        ["折窗同步核验", "表 A F5 与冻结表 B2 共同 25 日逐点最大差 0.0 MW；F6∪F7 漂移 +0.0084 pp"],
        ["打包代码等价性", f"表 A 525 例与表 B2 267 例逐点对比最大绝对差 {lock['overall_max_abs_diff_mw']:.3e} MW"],
    ]
    table(["检查项目", "实测结果"], aud_rows, [3.8, 12.6], 8.8, pad=1.6)

    head("4.8　全年 365 天接口运行效率与环境要求")
    eng_rows = [
        ["源码一致性", f"交付文件 solution.py SHA-256 = {lock['solution_sha256'][:16]}…（与实验版逐字节一致）"],
        ["受保护原件", "run.py 与 train.csv 保持原版未改动"],
        ["默认环境耗时", f"全年拟合 {b_def['fit_seconds']:.2f} s + 36 次预测 {b_def['predict_36_seconds']:.2f} s = {b_def['total_seconds']:.2f} s（< 30 s）"],
        ["单线程耗时", f"全年拟合 {b_sgl['fit_seconds']:.2f} s + 36 次预测 {b_sgl['predict_36_seconds']:.2f} s = {b_sgl['total_seconds']:.2f} s（< 30 s）"],
        ["接口与无状态", "严格读取 5 列 forecast 与 8 列 history；无磁盘写入；打乱顺序与逆序调用差均为 0.0 MW"],
        ["依赖库清单", "纯 CPU 标准科学栈：numpy、pandas、scipy、scikit-learn（无需 GPU 或联网）"],
    ]
    table(["验收维度", "实测指标"], eng_rows, [3.8, 12.6], 8.8, pad=1.6)

    head("4.9　12 月本地自测逐例明细（12 例）")
    crows = [[c["case_id"], c["date"], f"{c['naive_nMAE_pct']:.4f}", f"{c['solution_nMAE_pct']:.4f}", f"{c['signed_bias_pct']:+.4f}"] for c in dec["cases"]]
    compact = [[*crows[i][:1], crows[i][1][5:], *crows[i][2:], *crows[i + 6][:1], crows[i + 6][1][5:], *crows[i + 6][2:]] for i in range(6)]
    table(["例", "日期", "Naive", "HMM%", "偏差%", "例", "日期", "Naive", "HMM%", "偏差%"],
          compact, [1.1, 1.3, 1.5, 1.5, 1.8, 1.1, 1.3, 1.5, 1.5, 1.8], 8.2, pad=1.3)
    para("说明：向量化实现将全年训练与 36 次推理压至约 11 秒（余量近 2.7 倍）。12 月仅包含 4 个预测日、12 个已知样本，不作为最终冬季泛化成绩；正式盲测将由课程评测脚本在未见冬季样本上执行。", 9.4, after=2, line=1.18)


def summary_final():
    page("第五章　总结与参考文献")
    head("5.1　主要研究结论")
    para("1. 第一题（Agentic Workflow 基线复现）：在 PVOD station00.csv 上复现了 train_validation_test() 的三阶段滚动流程（训练集内 91 窗调参、验证集 32 窗按 MAE 选型、测试集 32 窗冻结评估）。AutoRidge 在验证与测试集均排第一，测试 MAE 0.350358，较 SeasonalNaive 降低 6.0%，RMSE 降至 0.697265。", 10.2)
    para("2. 第二题（五方法 × 2×3 交叉场景）：在同一工作流内将天气变化（平稳/剧烈）与输入窗口（3天/6天/14天）交叉为 6 个场景对比 5 种方法（均预测次日 96 步）。RidgeNWP 六格全胜，6 天中窗即吃掉主要增益，剧烈天 14d 较纯历史降 22.8%；Theta 呈短窗崩溃、14d 逆袭，LGBMHist 呈 U 型（6d 最优、14d 退化）。6 月 7 日骤晴与 6 月 6 日预报低估两个相邻窗口表明：已知预报能大幅降低剧烈天误差，但预报自身失准时仍需结合历史隐状态纠偏。", 10.1)
    para("3. 第三题（天气融合三态 HMM 与直搬对照）：充分利用全部天气输入构建三参数物理映射、晴空去周期、标准化三态共享 HMM 前向滤波与单参数平滑方案。1–11 月 7 折主验证（175 天）误差为 2.7651%，7/7 折胜岭回归基线（3.2488%，降 0.4837 pp），显著优于仅预报树（2.9977%）及直接迁移的第二题模型（RidgeNWP 3.3399%、LGBMNWP 3.3815%），假设 H1 获支持；同时优于连续卡尔曼滤波与 4/5 态 HMM，假设 H2 获支持。按学生包接口实现 solution.py，全年运行 10.90 s（单线程 11.07 s），12 月本地自测为 1.9778%（较昨日重放降 20.0%）。", 10.2)
    head("5.2　局限性与后续改进方向")
    para("① 平滑收益较集中：全局平滑较无平滑降 0.0128 pp 中 62.75% 来自 8 月第 4 折，秋季长窗持平；分档平滑 95% 置信区间跨 0，未显示额外优势。② 权重存在季节变化：α 从夏秋 0.60 回升至秋冬 0.75–0.85，后续可在全新冬季盲测上检验随季节因果滚动更新权重。③ 样本与残差限制：12 月仅 12 例且非独立盲测；残差分解显示剩余大头为日级天气突变（1.05 pp）与高频云团抖动（1.09 pp），正午 12–14 点平均轻度低估 1.48%，后续可探索轻量物理修正与样本充足时的小权重融合。", 10.2)
    note("复现入口：q1_q2_pvod/run_q2_v3_2x3.py（Q2 五方法 × 2×3 交叉场景）；q3_hmm/eda_stochastic.py、run_experiments.py、eval_q2_transfer.py（Q3 建模与 Q2 直搬对照）；Wanxiang_PV_Student/run.py（接口自测）。完整命令见仓库 README.md。")
    head("参考文献")
    refs = [
        "Antonanzas J, Osorio N, Escobar R, Urraca R, Martinez-de-Pison F J, Antonanzas-Torres F. Review of photovoltaic power forecasting. Solar Energy, 2016, 136: 78–111. DOI: 10.1016/j.solener.2016.06.069.",
        "Hyndman R J, Athanasopoulos G. Forecasting: Principles and Practice. 3rd ed. Melbourne: OTexts, 2021. Section 5.2, Some simple forecasting methods.",
        "Koenker R, Bassett G Jr. Regression Quantiles. Econometrica, 1978, 46(1): 33–50. DOI: 10.2307/1913643.",
        "Shenzhen Loop Area Institute. Mingyue Wanxiang: Renewable Energy Forecasting Agent from Model Selection to Long-Term Operation. GitHub, 2026. https://github.com/SLAI-wanxiang-automl/Wanxiang. Commit 065315cc5542dcdc6963332a47c5f21e691dbae8.",
        "Ke G, Meng Q, Finley T, Wang T, Chen W, Ma W, Ye Q, Liu T Y. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems 30, 2017.",
        "Rabiner L R. A tutorial on hidden Markov models and selected applications in speech recognition. Proceedings of the IEEE, 1989, 77(2): 257–286. DOI: 10.1109/5.18626.",
    ]
    for i, r in enumerate(refs, 1):
        para(f"[{i}]  {r}", 9.6, align=Align.LEFT, line=1.15, after=4)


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
