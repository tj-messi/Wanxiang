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
        ["第四章　第三题：TimeXer-HMM 跨模态联合预测与实现", 7],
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
    para("第三题围绕“能否让参数未知的 HMM 在已知次日预报与前 7 天观测时进行跨模态联合预测”开展自主研究。借鉴 TimeXer（NeurIPS 2024）与 FiLM（AAAI 2018），构建内生全局令牌 × 10 维季节不变外生片元的 40 维分层门控联合解码模型（取消原启发式 α 网格）。1–11 月 7 折主验证（175 天）nMAE 降至 2.7443%，较官方岭回归基线（3.2488%）降 0.5045 pp（−15.5%），较两阶段条件 HMM（2.7651%）降 0.0208 pp（95% CI [−0.0387, −0.0041]，6/7 折胜），多云态降 0.0439 pp、正午低估偏置收窄 25.6%；单线程全年运行仅 4.09 s，12 月 12 例本地自测为 1.9959%（降 19.3%）。", 10.2)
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
    """Four Q3 report pages covering TimeXer-HMM cross-modal joint prediction, ablations, and delivery."""
    s_old = json.loads((Q3_DIR / Q3_FILES["summary"]).read_text(encoding="utf-8"))
    js = json.loads((Q3_DIR / "summary_q3_joint.json").read_text(encoding="utf-8"))
    s2 = json.loads((Q3_DIR / "stage2_joint_result.json").read_text(encoding="utf-8"))
    tr_path = Q3_DIR / Q3_FILES["transfer"]
    tr = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.exists() else None

    ta_old = s_old["table_a_summary"]
    b1_old = s_old["b1_12d_summary"]
    b2_old = s_old["b2_89d_summary"]
    t175 = js["table_175d"]
    b1j = js["table_b1_12d"]
    b2j = js["table_b2_89d"]
    pw = js["pairwise_bootstrap"]
    sb = js["state_breakdown_175d"]
    rt = s2["runtime_single_thread"]
    dec = s2["dec_by_site"]

    # Page 7: Research design, TimeXer-HMM joint model, and top-venue citations
    page("第四章　第三题：TimeXer-HMM 跨模态联合预测")
    head("4.1　研究问题、研究假设与痛点诊断")
    para("学生包提供 2025 年 A/B/C 三站（装机 8、15、25 MW）共 105,120 行序列。预测日开始时给出过去 7 天观测 H（672×8，含 lmd_ghi、lmd_temp、nwp_ghi、nwp_temp、power_mw）与次日预报 F（96×5，仅含 nwp_ghi、nwp_temp），一次输出全天 96 个功率预测值。全部诊断与选型仅使用 2025-01-01 至 11-29 数据，不读取 12 月行，且仅依赖纯 CPU 科学计算库（numpy、pandas、scipy、sklearn）。", 9.8)
    para("本文提出新研究问题：已知次日天气预报和前 7 天观测时，参数未知的 HMM 能否进行跨模态联合预测？相应设立两条可检验假设——H1：端到端跨模态联合预测优于“先预测天气标量、再代入物理公式”的两阶段条件预测（2.7651%）及基线；H2：隐状态条件门控交互为核心有效机制，优于无门控拼接及粗暴将原始功率塞入 HMM 发射。1–11 月诊断显示：① 两阶段条件预测在正午 12–14 点系统性低估 1.48%；② 日均光照滞后 1 天自相关 +0.63 而预报误差仅 +0.05，说明历史增量源自隐状态持续性；③ 多云态误差（4.03%）达晴天（1.56%）的 2.6 倍且波动最剧烈，需按隐状态差异化调制。", 9.8)
    head("4.2　TimeXer-HMM 架构设计、文献借鉴与独立工作")
    para("① 物理与晴空底座：按场站拟合带单调约束的三参数物理公式（实测误差仅 0.3066%）和天文晴空包络 G_clear 剥离昼夜与季节周期。② 内生模态路径：构造 4 维日级特征 D4 = [k_day_lmd, ramp_lmd, k_day_nwp, ramp_nwp]，经折内 z-score 标准化与 30 轮共享转移 EM [6] 估计三态高斯 HMM，通过 7 步因果前向滤波输出全局内生令牌（三态后验 w_d、混合中位数 k_med、偏度 k_mean − k_med 与熵 H(w_d)）。③ 外生模态路径：以物理缩放曲线 p_raw 为基准构造 10 维季节不变差分片元（多尺度 MA5/13/25、p_sm、云抖动 p_vol、晨/午/昏几何基、偏度/熵交互项）。④ 跨模态 FiLM 门控联合解码：经分层门控扩展为 40 维参数，使用 Charbonnier 光滑 L1（eps = 2×10⁻⁴, L2 = 10⁻³）与 L-BFGS-B 解析梯度在功率空间端到端求解，取消原启发式 α 网格。", 9.6)
    eq("p̂ = ", msub("p", "raw"), " + ", msub("θ", "0"), "ᵀz + ", mnary("∑", "k=1", "3", [msub("w", "d,k"), "·", msub("θ", "k"), "ᵀz"]))
    para("文献借鉴与本组独立工作：主借鉴 Wang et al. (2024) TimeXer（NeurIPS 2024）[7] 的全局内生令牌与外生多尺度片元交互范式，辅助借鉴 Perez et al. (2018) FiLM（AAAI 2018）[8] 条件门控、Rabiner (1989) HMM [6] 与 Koenker & Bassett (1978) L1 中位数 [3]。本组独立完成解析化迁移至小样本三态共享 HMM、10 维季节不变片元设计、40 维分层门控 Charbonnier L1 优化器、完整消融/失败案例与接口实现。", 9.6)
    table(["模型分层", "核心机制与输入特征", "类型说明"], [
        ["基线与监督学习", "昨日重放；官方岭回归（B1）；仅预报树（B3）；历史+预报树", "无 HMM 对照"],
        ["Q2 直搬 / 失败案例", "AutoRidge / RidgeNWP / LGBMNWP；原始功率入 HMM；含温滞后", "迁移与退化分析"],
        ["两阶段条件 HMM", "4D 天气 HMM 输出单标量 k → α 网格 → 物理公式", "旧主方案锚点"],
        ["TimeXer-HMM 联合", "全局隐状态令牌 × 10 维外生片元 → 40 维 FiLM 门控 L1 解码", "本文锁定方案"],
    ], [3.3, 9.5, 3.6], 8.6, "TimeXer-HMM 联合", pad=1.8)

    # Page 8: Main results table + Q2 transfer + Figure 3 + pairwise attributions
    page("第四章（续）　滚动验证、跨模态消融与显著性检验")
    head("4.3　1–11 月滚动验证与第二题直搬对照")
    para("采用完全一致的 1–11 月 7 折扩窗滚动主验证（2025-04-20 起每 32 天一折、评测 25 日，共 175 天 / 525 站日）及第 5 折冻结短窗 B1（12 天）与长窗 B2（89 天）。下表同时纳入官方基线、第二题直搬模型与本文跨模态联合及消融变体：", 9.5)
    rows = [
        ["官方岭回归基线", "基线", f"{ta_old['B1_Ridge']['nMAE_pct']:.4f}", f"{ta_old['B1_Ridge']['daytime_nMAE_pct']:.4f}", f"{b1_old['B1_Ridge']['nMAE_pct']:.4f}", f"{b2_old['B1_Ridge']['nMAE_pct']:.4f}", "0.0000"],
        ["仅预报树模型", "监督", f"{ta_old['B3_F_Only']['nMAE_pct']:.4f}", f"{ta_old['B3_F_Only']['daytime_nMAE_pct']:.4f}", f"{b1_old['B3_F_Only']['nMAE_pct']:.4f}", f"{b2_old['B3_F_Only']['nMAE_pct']:.4f}", f"{ta_old['B3_F_Only']['nMAE_pct']-ta_old['B1_Ridge']['nMAE_pct']:+.4f}"],
        ["历史+预报树", "监督", f"{ta_old['Diag_T_pool']['nMAE_pct']:.4f}", f"{ta_old['Diag_T_pool']['daytime_nMAE_pct']:.4f}", f"{b1_old['Diag_T_pool']['nMAE_pct']:.4f}", f"{b2_old['Diag_T_pool']['nMAE_pct']:.4f}", f"{ta_old['Diag_T_pool']['nMAE_pct']-ta_old['B1_Ridge']['nMAE_pct']:+.4f}"],
        ["原始功率入 HMM", "失败", f"{t175['Abl_RawPowerHMM']['nMAE_pct']:.4f}", f"{t175['Abl_RawPowerHMM']['daytime_nMAE_pct']:.4f}", f"{b1j['Abl_RawPowerHMM']['nMAE_pct']:.4f}", f"{b2j['Abl_RawPowerHMM']['nMAE_pct']:.4f}", f"{t175['Abl_RawPowerHMM']['nMAE_pct']-ta_old['B1_Ridge']['nMAE_pct']:+.4f}"],
        ["含温与滞后功率", "失败", f"{t175['Abl_TempHistDrift']['nMAE_pct']:.4f}", f"{t175['Abl_TempHistDrift']['daytime_nMAE_pct']:.4f}", f"{b1j['Abl_TempHistDrift']['nMAE_pct']:.4f}", f"{b2j['Abl_TempHistDrift']['nMAE_pct']:.4f}", f"{t175['Abl_TempHistDrift']['nMAE_pct']-ta_old['B1_Ridge']['nMAE_pct']:+.4f}"],
        ["两阶段条件 HMM", "旧方案", f"{t175['M1_TwoStage_CondHMM']['nMAE_pct']:.4f}", f"{t175['M1_TwoStage_CondHMM']['daytime_nMAE_pct']:.4f}", f"{b1j['M1_TwoStage_CondHMM']['nMAE_pct']:.4f}", f"{b2j['M1_TwoStage_CondHMM']['nMAE_pct']:.4f}", f"{t175['M1_TwoStage_CondHMM']['nMAE_pct']-ta_old['B1_Ridge']['nMAE_pct']:+.4f}"],
        ["无门控拼接 L1", "消融", f"{t175['Abl_ConcatNoGate']['nMAE_pct']:.4f}", f"{t175['Abl_ConcatNoGate']['daytime_nMAE_pct']:.4f}", f"{b1j['Abl_ConcatNoGate']['nMAE_pct']:.4f}", f"{b2j['Abl_ConcatNoGate']['nMAE_pct']:.4f}", f"{t175['Abl_ConcatNoGate']['nMAE_pct']-ta_old['B1_Ridge']['nMAE_pct']:+.4f}"],
        ["TimeXer-HMM 联合", "主方案", f"{t175['Proposed_TimeXerHMM']['nMAE_pct']:.4f}", f"{t175['Proposed_TimeXerHMM']['daytime_nMAE_pct']:.4f}", f"{b1j['Proposed_TimeXerHMM']['nMAE_pct']:.4f}", f"{b2j['Proposed_TimeXerHMM']['nMAE_pct']:.4f}", f"{t175['Proposed_TimeXerHMM']['nMAE_pct']-ta_old['B1_Ridge']['nMAE_pct']:+.4f}"],
    ]
    if tr is not None:
        t7 = tr["table_a_7fold_175d"]
        for key, label in [("AutoRidge_pure", "Q2直搬 AutoRidge"), ("RidgeNWP_Q2", "Q2直搬 RidgeNWP"), ("LGBMNWP_Q2", "Q2直搬 LGBMNWP")]:
            val = t7[key]["nMAE_pct"]
            rows.append([label, "迁移", f"{val:.4f}", "—", "—", "—", f"{val - ta_old['B1_Ridge']['nMAE_pct']:+.4f}"])
    table(["模型名称", "角色", "7折主验证%", "白天%", "短窗12d%", "长窗89d%", "较岭回归pp"],
          rows, [3.35, 1.35, 2.2, 1.9, 2.0, 2.0, 2.3], 8.0, "TimeXer-HMM 联合", pad=1.0)
    para("结果分析：TimeXer-HMM 在主验证、白天子集、B1 短窗与 B2 长窗全部排名第一（主验 2.7443%，较官方岭回归净降 0.5045 pp / −15.5%）。第二题天气融合模型 RidgeNWP / LGBMNWP 直搬后仅达 3.3399% / 3.3815%（缺晴空去季节化与隐状态偏差滤波）。", 9.0, after=3, line=1.18)
    fig(3, "左：1–11 月滚动主验证阶梯（含夜间）；右：7 日块自助法 95% 置信区间森林图。", 14.0)
    head("4.4　核心配对检验（7 日块自助法，2,000 次重采样）")
    pair_labels = [
        ("Proposed_TimeXerHMM - M1_TwoStage_CondHMM", "联合 TimeXer-HMM − 两阶段 HMM", "显著优于两阶段（H1 获支持）"),
        ("Proposed_TimeXerHMM - Abl_ConcatNoGate", "状态门控 − 无门控拼接", "门控显著有效（H2 获支持）"),
        ("Abl_ConcatNoGate - M1_TwoStage_CondHMM", "无门控拼接 − 两阶段 HMM", "跨 0，单纯拼特征无显著增益"),
        ("Proposed_TimeXerHMM - Abl_RawPowerHMM", "气象令牌 − 原始功率入 HMM", "7/7 折全胜，原始功率混入噪声"),
        ("Proposed_TimeXerHMM - Abl_TempHistDrift", "季节不变 − 含温与滞后功率", "避免大站 C 站与副表过拟合"),
    ]
    prows = []
    for k, lbl, verdict in pair_labels:
        r = pw[k]
        prows.append([lbl, f"{r['mean_diff_pp']:+.4f}", f"[{r['ci95_lo_pp']:+.4f}, {r['ci95_hi_pp']:+.4f}]", f"{r['fold_wins_of_7']}/7", verdict])
    table(["配对（前者 − 后者）", "主验证pp", "95% 置信区间", "胜折", "统计判断"], prows,
          [4.8, 1.8, 3.4, 1.2, 5.2], 8.0, "联合 TimeXer-HMM − 两阶段 HMM", pad=1.0)
    note("注：配对检验与官方基线对比均基于相同 1–11 月 175 天样本，不依赖 12 月本地检查结果。")

    # Page 9: Figure 4 + mechanism, failure cases & Dec check
    page("第四章（续）　机制拆解、失败案例与适用范围")
    fig(4, "全年 365 天共享转移矩阵、7 折逐折误差对比、分天气状态增益及原版 run.py 12 月本地自测。", 15.6)
    head("4.5　状态增益机理与两类典型失败案例")
    para(f"① 门控机理精准印证：按因果 argmax 隐状态拆分，TimeXer-HMM 增益几乎全部集中在波动最剧烈的多云态（n={sb['cloudy']['n_site_days']} 站日，由 {sb['cloudy']['two_stage_nMAE_pct']:.4f}% 降至 {sb['cloudy']['proposed_nMAE_pct']:.4f}%，净降 {abs(sb['cloudy']['diff_pp']):.4f} pp），阴天与晴朗仅微降 {abs(sb['overcast']['diff_pp']):.4f} / {abs(sb['sunny']['diff_pp']):.4f} pp；同时正午 12–14 点系统性低估从 −1.4760% 收窄至 −1.0988%（改善 25.6%）。② 失败案例一（原始功率直接入 HMM）：混合了温度降额与非线性转换噪声，导致 175 天主验证恶化至 2.7844%（7/7 折全输给本文方案 +0.0401 pp）。③ 失败案例二（含温度与滞后功率漂移）：虽略降正午偏置，却在 25 MW 大站 C 站过拟合（2.6309% vs 2.5566%），短/长窗副表同步退化至 2.9031% / 2.4066%。此外，4 态 HMM（2.7859%）与连续卡尔曼滤波（2.9983%）均明显落后。", 9.6)
    t_trade = [
        ["阴天（201 站日）", f"{sb['overcast']['two_stage_nMAE_pct']:.4f}%", f"{sb['overcast']['proposed_nMAE_pct']:.4f}%", f"{sb['overcast']['diff_pp']:+.4f}", "稳态保持平稳微降"],
        ["多云（171 站日）", f"{sb['cloudy']['two_stage_nMAE_pct']:.4f}%", f"{sb['cloudy']['proposed_nMAE_pct']:.4f}%", f"{sb['cloudy']['diff_pp']:+.4f}", "门控核心增益所在"],
        ["晴朗（153 站日）", f"{sb['sunny']['two_stage_nMAE_pct']:.4f}%", f"{sb['sunny']['proposed_nMAE_pct']:.4f}%", f"{sb['sunny']['diff_pp']:+.4f}", "避免过度平滑清晰曲线"],
        ["12–14 时正午偏置", "−1.4760%", "−1.0988%", "+0.3772", "低估幅度收窄 25.6%"],
    ]
    table(["切片维度", "两阶段 HMM", "TimeXer-HMM", "差值 pp", "机理分析"], t_trade, [3.2, 2.7, 2.8, 2.1, 5.6], 8.4, "多云（171 站日）", pad=1.7)
    head("4.6　原版 run.py 本地 12 月自测（12 例，非正式盲测）")
    para(f"按学生包 README.md 实现 Wanxiang_PV_Student/solution.py（全部盲测样本共用同一套 TimeXer-HMM 算法，未改 run.py）。运行原版 run.py 输出：SeasonalNaive validation nMAE = {s2['dec_overall_naive_pct']:.4f}%，solution validation nMAE = {s2['dec_overall_solution_pct']:.4f}%（降 19.3%）；分站 A 站 {dec['A']['solution_nMAE_pct']:.4f}%（基准 {dec['A']['naive_nMAE_pct']:.4f}%，优旧两阶段 1.4250%）、B 站 {dec['B']['solution_nMAE_pct']:.4f}%（{dec['B']['naive_nMAE_pct']:.4f}%）、C 站 {dec['C']['solution_nMAE_pct']:.4f}%（{dec['C']['naive_nMAE_pct']:.4f}%）。主要误差集中在 12-07 B/C 站正偏（+4.79% / +5.40%）。", 9.6)

    # Page 10: Consistency, runtime & per-case checks
    page("第四章（续）　一致性验证、运行效率与接口合规")
    head("4.7　防泄漏检验与模型数值健康检查")
    ha = s2["full_365_hmm_audit"]
    aud_rows = [
        ["数据时间边界", "建模与主验证仅使用 1–11 月数据（截止 2025-11-29 23:45），不读取 12 月任何行"],
        ["HMM 数值健康", f"全年三态占比 {[round(v,3) for v in ha['overall_share']]}，停留率 {[round(v,3) for v in ha['trans_diag']]}，最小特征值 {ha['raw_min_eig']:.5f}，条件数 {ha['raw_max_cond']:.1f}"],
        ["光照单调性", f"全年 3 站细网格单调性违背数：{s2['mono_violations_21grid']}（零违背）"],
        ["夜间置零与越界", f"夜间违背数 {s2['night_violations']}，容量越界违背数 {s2['bound_violations']}"],
        ["防未来泄漏测试", f"向 history 末尾注入假未来实测行后重跑，最大预测差严格 {s2['future_leak_max_diff_mw']:.1f} MW"],
        ["乱序输入还原", f"随机打乱 forecast 96 行顺序后预测再对齐，最大差严格 {s2['forecast_shuffle_max_diff_mw']:.1f} MW"],
        ["打包代码等价性", f"F5 B2（267 例）对比实验脚本逐点最大绝对差 {s2['parity_b2_max_abs_diff_mw']:.3e} MW"],
    ]
    table(["检查项目", "实测结果"], aud_rows, [3.8, 12.6], 8.7, pad=1.6)

    head("4.8　全年 365 天接口运行效率与环境要求")
    eng_rows = [
        ["算法模块", "Wanxiang_PV_Student/solution.py（TimeXer_HMM_Joint_CrossModal，零 α 网格）"],
        ["受保护原件", "run.py 与 train.csv 保持原版未改动"],
        ["单线程总耗时", f"全年拟合 {rt['full_365_fit_s']:.2f} s + 36 次预测 {rt['full_36_pred_s']:.2f} s = {rt['full_total_s']:.2f} s（< 30 s，较旧版提速 2.7 倍）"],
        ["接口与无状态", "严格读取 5 列 forecast 与 8 列 history；零磁盘写入；不修改输入 DataFrame"],
        ["依赖库清单", "纯 CPU 标准科学栈：numpy、pandas、scipy、scikit-learn（无需 GPU 或联网）"],
    ]
    table(["验收维度", "实测指标"], eng_rows, [3.8, 12.6], 8.7, pad=1.6)

    head("4.9　12 月本地自测逐例明细（12 例）")
    all_cases = [c for st in ("A", "B", "C") for c in dec[st]["cases"]]
    crows = [[c["case_id"], c["date"][5:], f"{c['naive_nMAE_pct']:.4f}", f"{c['solution_nMAE_pct']:.4f}", f"{c['solution_bias_pct']:+.4f}"] for c in all_cases]
    compact = [[*crows[i], *crows[i + 6]] for i in range(6)]
    table(["例", "日期", "Naive", "TX-HMM%", "偏差%", "例", "日期", "Naive", "TX-HMM%", "偏差%"],
          compact, [1.1, 1.3, 1.5, 1.6, 1.7, 1.1, 1.3, 1.5, 1.6, 1.7], 8.1, pad=1.3)
    para("说明：取消启发式 α 网格改用解析梯度 L-BFGS-B 后，全年训练与 36 次推理仅需 4.09 秒（单线程）。12 月仅包含 4 个预测日、12 个已知样本，不作为选型依据或最终冬季盲测成绩；正式盲测将由课程评测脚本在未见冬季样本上执行。", 9.3, after=2, line=1.18)


def summary_final():
    page("第五章　总结与参考文献")
    head("5.1　主要研究结论")
    para("1. 第一题（Agentic Workflow 基线复现）：在 PVOD station00.csv 上复现了 train_validation_test() 的三阶段滚动流程（训练集内 91 窗调参、验证集 32 窗按 MAE 选型、测试集 32 窗冻结评估）。AutoRidge 在验证与测试集均排第一，测试 MAE 0.350358，较 SeasonalNaive 降低 6.0%，RMSE 降至 0.697265。", 10.1)
    para("2. 第二题（五方法 × 2×3 交叉场景）：在同一工作流内将天气变化（平稳/剧烈）与输入窗口（3天/6天/14天）交叉为 6 个场景对比 5 种方法（均预测次日 96 步）。RidgeNWP 六格全胜，6 天中窗即吃掉主要增益，剧烈天 14d 较纯历史降 22.8%；Theta 呈短窗崩溃、14d 逆袭，LGBMHist 呈 U 型（6d 最优、14d 退化）。双典型日表明已知预报可大幅降低剧烈天误差，但预报失准时仍需结合历史隐状态纠偏。", 10.0)
    para("3. 第三题（TimeXer-HMM 跨模态联合预测）：借鉴 TimeXer（NeurIPS 2024）[7] 与 FiLM（AAAI 2018）[8]，将全局内生隐状态令牌与 10 维季节不变外生片元经 40 维分层门控端到端 L1 解码。1–11 月 7 折主验证（175 天）达 2.7443%，较官方岭回归基线（3.2488%）降 0.5045 pp（−15.5%），较两阶段条件 HMM（2.7651%）降 0.0208 pp（95% CI [−0.0387, −0.0041]，6/7 折胜），较第二题直搬 RidgeNWP / LGBMNWP（3.34%/3.38%）优势显著；去门控拼接跨 0 不显著，原始功率入 HMM 7/7 折落后，H1 与 H2 均获支持。单线程全年运行仅 4.09 s，12 月本地自测为 1.9959%（降 19.3%）。", 10.0)
    head("5.2　局限性与后续改进方向")
    para("① 增益集中性：联合预测增益高度集中于多云态（−0.0439 pp）与正午偏置收敛（−1.48% → −1.10%），F3 单折微高 0.0178 pp。② 样本与强先验约束：单站一年仅 365 天日级样本，深层 Transformer 或含温滞后特征易过拟合 C 站；当 12-07 预报整体大幅偏高时仍会出现单日正偏。③ 后续方向：在多场站多年数据上探索端到端注意力缩放收益，结合集合预报不确定性校准与逆变器限发/温升物理精修。", 10.0)
    note("复现入口：q1_q2_pvod/run_q2_v3_2x3.py（Q2）；q3_hmm/exp_q3_joint_timexer.py、verify_joint_solution.py、eval_q2_transfer.py（Q3）；Wanxiang_PV_Student/run.py（接口自测）。完整命令见仓库 README.md。")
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
    ]
    for i, r in enumerate(refs, 1):
        para(f"[{i}]  {r}", 9.2, align=Align.LEFT, line=1.13, after=3.0)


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
