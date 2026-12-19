"""Build the Tongji report from the frozen tables. WPS only opens a temporary copy."""
from pathlib import Path
import sys
import json
import shutil
import tempfile
import pandas as pd
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
from omml_utils import omath, msub, mfrac, mnary

template=OUT/"同济大学报告模板.docx"
target=OUT/"随机过程期末作业报告.docx"
team=json.loads((ROOT/"team.json").read_text(encoding="utf-8-sig"))
pv=ROOT/"q1_q2_pvod/tables"
q=ROOT/"q3_experiments/results"
doc=Document(template)
sec=doc.sections[0]
sec.left_margin=sec.right_margin=Cm(2.25)
sec.top_margin=sec.bottom_margin=Cm(2.2)
sec.header_distance=sec.footer_distance=Cm(1.2)
sec.different_first_page_header_footer=True
grid=sec._sectPr.find(qn("w:docGrid"))
if grid is not None:
    sec._sectPr.remove(grid)
navy,muted,ink,accent="1B365D","50677F","213245","AC4400"
center=Align.CENTER

def xml(tag,**attrs):
    el=OxmlElement("w:"+tag)
    for k,v in attrs.items():
        el.set(qn("w:"+k),str(v))
    return el

def text(p,s,size=11,color=ink,bold=False,face=None):
    r=p.add_run(str(s))
    face=face or ("微软雅黑" if bold else "宋体")
    r.font.name="Calibri" if face!="Consolas" else face
    r.font.size=Pt(size)
    r.font.bold=bold
    r.font.color.rgb=RGBColor.from_string(color)
    r._r.get_or_add_rPr().rFonts.set(qn("w:eastAsia"),face)

def fmt(p,align,before,after,line):
    f=p.paragraph_format
    p.alignment=align
    f.space_before=Pt(before)
    f.space_after=Pt(after)
    f.line_spacing=line
    f.first_line_indent=Pt(0)
    f.widow_control=False
    return p

def para(s,size=11.5,color=ink,bold=False,before=0,after=6,align=Align.JUSTIFY,line=1.31,face=None):
    p=fmt(doc.add_paragraph(),align,before,after,line)
    text(p,s,size,color,bold,face)
    return p

def page(title):
    p=para(title,19,navy,True,after=12,align=Align.LEFT)
    p.paragraph_format.page_break_before=True
    p._p.get_or_add_pPr().append(xml("outlineLvl",val=0))

def head(s):
    para(s,13,navy,True,before=5,after=4,align=Align.LEFT)

def note(s):
    para(s,10,muted,after=6,line=1.18)

def eq(*parts):
    fmt(doc.add_paragraph(),center,3,8,1.1)._p.append(omath(list(parts)))

def fig(n,caption,width=16.4):
    path=next((ROOT/"figures").glob(f"fig{n}_*.png")) if n in [1,3] else next(
        p for p in (ROOT/"figures").glob(f"fig{n}_*.png") if "codex" not in p.name)
    fmt(doc.add_paragraph(),center,4,1,1.0).add_run().add_picture(str(path),width=Cm(width))
    para(f"图 {n}   {caption}",10,muted,align=center,after=7,line=1.13)

def table(headers,rows,widths,size=10.5,highlight=None):
    t=doc.add_table(rows=0,cols=len(headers))
    t.autofit=False
    for col,w in zip(t.columns,widths):
        col.width=Cm(16.4*w/sum(widths))
    border=xml("tblBorders")
    for side in ["top","bottom","insideH","insideV","left","right"]:
        border.append(xml(side,val="single" if side in ["top","bottom"] else "nil",sz=11,color=navy))
    t._tbl.tblPr.append(border)
    for i,row in enumerate([headers,*rows]):
        cells=t.add_row().cells
        for j,(c,v,w) in enumerate(zip(cells,row,widths)):
            c.width=Cm(16.4*w/sum(widths))
            pad=1.5 if len(headers)==8 else 3
            p=fmt(c.paragraphs[0],Align.LEFT if j==0 or len(headers)==2 else center,pad,pad,1.1)
            hot=highlight is not None and row[0]==highlight
            text(p,v,size,accent if hot else navy if not i else ink,not i or hot)
            if i==0:
                b=xml("tcBorders")
                b.append(xml("bottom",val="single",sz=6,color=muted))
                c._tc.get_or_add_tcPr().append(b)
    fmt(doc.add_paragraph(),center,0,0,Pt(6))

def cover():
    for p in doc.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    for t in doc.tables:
        t._tbl.getparent().remove(t._tbl)
    for part in [sec.first_page_header,sec.first_page_footer,sec.header,sec.footer]:
        part.paragraphs[0].clear()
    text(fmt(sec.header.paragraphs[0],Align.RIGHT,0,0,1.0),"同济大学    /    随机过程    /    次日光伏功率预测",9,muted)
    foot=fmt(sec.footer.paragraphs[0],center,0,0,1.0)
    foot._p.append(xml("fldSimple",instr="PAGE"))
    para("随机过程   /   期末实验报告",16,muted,True,before=38,after=16,align=center)
    para("基于随机过程视角的光伏功率预测",24,navy,True,after=10,align=center)
    para("工作流复现、场景误差与自主建模检验",16,navy,after=54,align=center)
    para(team["members"],15,navy,True,after=15,align=center)
    para("GitHub 个人账号："+team["github"],12,ink,after=6,align=center)
    para(team["fork"],12,navy,after=8,align=center)
    para(pd.Timestamp(team["date"]).strftime("%Y年%m月%d日"),13,muted,before=28,align=center)
    page("目录与小组信息")
    table(["章次与内容","起始页"],[
        ["第一章　任务背景与随机过程建模框架",3],
        ["第二章　第一题：明月·万象路线 B 工作流复现",4],
        ["第三章　第二题：多方法对比与场景误差",5],
        ["第四章　第三题：次日光伏功率预测与盲测实现",7],
        ["第五章　总结与参考文献",11]],[13,3],11)
    head("小组信息")
    table(["项目","内容"],[
        ["GitHub 个人账号",team["github"]],["Fork 仓库地址",team["fork"]],
        ["姓名与学号",team["members"]],["具体分工",team["contribution"]],
        ["汇报日期",team["date"]]],[4.5,12])
    head("摘要")
    para("同一场站昨天的功率曲线能为今天提供多少信息？在 PVOD 的 32 个测试窗中，AutoRidge 的平均绝对误差比重复昨日曲线低 6.0%。按预报辐照变化分组后，小变化组的平均绝对误差反而由昨日曲线领先。")
    para("在另一个三站模拟数据集上，我们把问题改为：给定次日气象预报，过去七天的观测还能否降低误差？两个历史方案均未满足预先约定的全部条件，最终提交只使用预报的中位数回归。它在模拟回放优于原版岭回归，在 12 月公开复核中则落后 0.1417 个百分点。")
    note("关键词：离散时间随机过程；滚动评测；光伏功率；分位数回归；隐马尔可夫模型")

def intro():
    page("第一章　任务背景与随机过程建模框架")
    head("1.1　预测起点决定可用信息")
    para("把场站 s 每隔 15 分钟记录的功率记为 Y。观测曲线是离散时间随机过程的一条样本路径。日照使同一时刻的功率具有重复结构，云量等变化却可能改变整段曲线。光伏预测研究常同时考察历史功率与气象预报 [1]。我们先区分预测起点能看到哪些数据，再比较预测误差。")
    eq(msub("Ŷ","s,t+h")," = ",msub("f","h"),"(",msub("I","s,t"),"),     h = 1, …, 96")
    para("第一、二题中，t 是最后一个已知功率点。信息集 I 仅提供历史功率；气象字段在预测结束后用于分组和核对。季节朴素法把上一周期的同刻功率直接作为预测 [2]。这给出了检验更复杂模型的可比起点。")
    eq(msub("Ŷ","s,t+h")," = ",msub("Y","s,t+h−96"))
    head("1.2　已知预报后，历史是否仍有增量？")
    para("第三题在预测日 d 开始时同时给出当天 96 点气象预报 F 和此前七天的同站观测 H。模拟器按日更新不可观测的天气状态 Z。即使 Z 具有马尔可夫性，功率本身也未必满足同一性质。预报可能已经包含了历史状态能解释的大部分信息。")
    eq("P(",msub("Z","d")," | ",msub("Z","1:d−1"),") = P(",msub("Z","d")," | ",msub("Z","d−1"),")")
    para("在绝对误差下，条件中位数是最优点预测之一 [3]。比较仅给出 F 与同时给出 F、H 时的估计误差，可以检验特定学习器能否利用历史，而非直接检验隐状态是否存在。")
    head("1.3　统一样本，区分评分分母")
    eq("MAE = ",mfrac("1","n"),mnary("∑","i=1","n",["|",msub("Ŷ","i")," − ",msub("Y","i"),"|"]))
    para("RMSE 是同批点的均方误差开根号，对大偏差赋予更高权重。前两题的相对误差以训练峰值为分母，第三题按各站装机容量归一。两个数据集不比较归一误差大小。下文 pp 表示百分点，差值均为前者减后者。")

def pvod():
    page("第二章　第一题：路线 B 滚动评测复现")
    head("2.1　训练内搜索，验证选型，测试计分")
    para("固定明月·万象 [4] 提交 065315cc，在 packages/energy-expert 运行 PVOD 示例。station00.csv 经排序、去重并截取最后断点后的连续序列，保留 15,802 点。训练、验证、测试依次为 9,481、3,160、3,161 点。")
    para("训练段内用 91 个滚动窗搜索。验证和测试分别用段首之前的全部历史拟合，段内冻结权重，逐窗更新已知功率。两段各计 32 个完整窗，尾部 88 和 89 点不计。验证 MAE 决定排名。AutoRidge 选中滞后 96、无截距、惩罚系数 4.5620。")
    para("python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv\n--models SeasonalNaive AutoRidge --h 96 --step 96 --context 672\n--season-length 96 --num-samples 3 --top-k 2 --plot --plot-seed 42 --output outputs/q1",9,navy,align=Align.LEFT,line=1.1,face="Consolas")
    note("以上为同一条命令。Windows 11，Python 3.12.4，CPU 隔离环境，45 个锁定包；MLForecast 1.0.2，scikit-learn 1.6.1。搜索种子 0，抽图种子 42。第一题耗时 78.53 秒。")
    head("2.2　验证与测试排名一致")
    rank=pd.read_csv(pv/"q1/ranking.csv")
    table(["模型","验证排名","验证 MAE","测试 MAE","测试 RMSE"],
          [[r.model,r.validation_rank,f"{r.mae_val:.6f}",f"{r.mae_test:.6f}",f"{r.rmse_test:.6f}"] for r in rank.itertuples()],[4,3,3,3,3.4])
    para("AutoRidge 的测试 MAE 下降 6.0%。表中从多模型测试对比表排除集成行；test_scores.csv 只记录冠军。图 1 取种子 42 抽中五窗中最早的一窗。",11)
    fig(1,"2019-05-13 17:45 起的 96 点预测。时间沿用原始记录。",13.8)
    page("第三章　第二题：多方法对比与场景误差")
    head("3.1　三法使用相同的预测起点")
    para("第二题只增加 AutoLGBM [5]，改为 --top-k 3 和 --output outputs/q2，耗时 287.97 秒。两种共有模型的测试预测逐点一致。三个模型均只用历史功率。每窗从 17:45 开始，计算 96 个 nwp_globalirrad 的和 S，不换算能量。")
    eq(msub("D","j")," = |",msub("S","j")," − ",msub("S","j−1"),"|")
    para("训练段对齐 98 个完整窗，97 个相邻差的中位数为 709.28。D 不超过该值归入小变化组，余下归入大变化组。测试首窗与紧前 96 点比较。日间指预报辐照大于零，分别保留 460/768 和 1,379/2,304 点。各组将入选点合并后计算 RMSE。")
    head("3.2　平均 MAE 的领先者随分组改变")
    z=pd.read_csv(pv/"q2/change.csv").set_index(["change","model","mask"])
    rows=[]
    for g,label in [("small","小 / 8"),("large","大 / 24")]:
        for m in ["SeasonalNaive","AutoRidge","AutoLGBM"]:
            a,b=[z.loc[(g,m,k)] for k in ["all","nwp_positive"]]
            rows.append([m,label,*[f"{x:.6f}" for x in (a.mae,a.rmse,b.mae,b.rmse)],f"{a.nmae_train_peak_pct:.2f}"])
    table(["方法","组 / 窗","全天 MAE","全天 RMSE","日间 MAE","日间 RMSE","相对 %"],rows,[3.3,1.7,2.4,2.5,2.4,2.5,1.6],9.5)
    note("相对误差 = 全天 MAE / 训练峰值 5.125781 × 100%。原始功率未标明容量，不按 MW 解读。")
    para("小变化组 SeasonalNaive 比 AutoRidge 低 0.012245，逐窗胜 5/8；大变化组 AutoRidge 低 0.033896，胜 15/24。各组删除任一窗后，均差方向不变。反转只针对本样本的平均 MAE。小变化组全天 RMSE 仍是 AutoRidge 更低，0.299542 对 0.311156。")
    head("3.3　AutoLGBM 的原始输出与事后复算")
    para("验证 MAE 0.745221，排名第三；全测试 MAE 0.902125，RMSE 1.412265。原配置为 L1 目标、80 棵树、每树至多两叶。预测均值 0.370345，实测均值 1.223705，有 1,068 点低于 −10⁻⁸。事后把负值置零，MAE 为 0.841281。主结果保留原值。")
    para("未分别控制搜索预算和输出约束，无法把误差归于三次搜索或负值。以上结果只描述这次流水线选中的配置，不能推及其他树模型。")
    page("第三章　辐照变化与功率误差个例")
    head("3.4　按验证冠军的最大测试误差选窗")
    para("先在三法中确定验证 MAE 最低的 AutoRidge，再取其测试 MAE 最大的窗，并列取最早的 origin。该窗最后一个已知点为 2019-06-07 17:30，预测从 17:45 到翌日 17:30，MAE 为 0.725949。")
    fig(2,"左：全天误差。右：功率读左轴，辐照度读右轴；两轴量纲不同。")
    para("与前窗相比，预报辐照和增加 14,394.16，实测增加 12,843。实测平均功率从 0.897546 升至 1.421008，AutoRidge 只预测了 0.695097。在这个窗口里，依赖历史功率的预测没有跟上出力抬升。")
    head("3.5　预报变化与实测变化并不总是同向")
    opp=pd.read_csv(pv/"q2/opposite.csv")
    table(["预测起点（2019）","预报辐照和之差","实测辐照和之差","分组"],
          [[r.start[5:16],f"{r.delta_nwp:+.2f}",f"{r.delta_lmd:+.0f}","小变化" if r.change=="small" else "大变化"] for r in opp.itertuples()],[5,4,4,3])
    para("32 窗中有 3 窗方向相反。若按训练段辐照预报总和中位数 13,985.825 划低、高组，低组仅 3 窗，高组 29 窗。按 SeasonalNaive、AutoRidge、AutoLGBM 顺序，低组全天 MAE 为 0.4795、0.5681、0.3996，高组为 0.3617、0.3278、0.9541。样本不均衡，仅列作描述。")
    head("3.6　从个例到可检验的问题")
    para("若关心小变化窗的典型绝对偏差，重复昨日曲线是有竞争力的基准；若更重视较大的误差，两组 RMSE 都支持 AutoRidge。原文件缺少预报发布时间，不能直接把分组当作上线切换规则。第三题明确提供次日预报，因而可以单独检验历史的增量。")

def study():
    page("第四章　第三题：次日光伏功率预测与盲测实现")
    head("4.1　日辐照持续，预报误差也持续吗？")
    para("学生包模拟了 2025 年 A、B、C 三站的功率与气象序列，共 105,120 行，装机容量依次为 8、15、25 MW。每个样本用同站过去七天 672 点和目标日 96 点预报，一次给出 00:00 至 23:45 的 96 个功率值。")
    table(["截至 11 月 29 日的描述统计","A 站","B 站","C 站"],[
        ["实测日辐照和的一阶相关","0.699","0.725","0.612"],
        ["辐照预报日均误差的一阶相关","0.023","0.006","0.027"]],[9,2.5,2.5,2.5])
    para("日均误差取预报减实测。弱一阶相关不能证明误差独立。研究假设是：若前七天还包含预报未表达的信息，加入历史特征或状态滤波后，误差应在不同开发折和回放期持续下降。上述统计覆盖回放段，因此回放不能视作独立盲测。")
    head("4.2　先固定样本和规则，再比较模型")
    sch=pd.read_csv(q/"schedule.csv")
    table(["阶段","训练截止","样本区间（2025 年）","三站例数","用途"],
        [[a,r.train_end[5:],r.start[5:]+" 至 "+r.end[5:],r.cases,b] for a,b,r in zip(
        ["开发 1","开发 2","开发 3","开发 4","回放","公开"],["开发选型"]*4+["参与选模","锁模后复核"],sch.itertuples())],[2.5,3,5,2.5,3.5])
    para("每段用当时可见的全部训练日拟合一次。每站连续切分不重叠的八天样本，第八天预测。12 月公开预测日为 7、15、23、31 日。按站用全部点（含夜间）计算 MAE，再除容量 C，三站等权。配对胜日也先按日平均三站误差。")
    eq("nMAE (%) = ",mfrac("100","3"),mnary("∑","s=1","3",mfrac(msub("MAE","s"),msub("C","s"))))
    para("无历史池含原岭回归、M1 两版、M2 和 M4 静态版。四折平均最低者为基准。历史方案须开发均值更低、至少胜三折、回放仍更低；M4 还须同步胜过静态版。若均失败，保留无历史基准。公开复核不参与选拔，正式盲测结果未知。")
    page("第四章　模型构造与受控消融")
    head("4.3　两条基线和两种预报回归")
    para("SeasonalNaive 复制前一天同刻功率。原版 M0_Ridge 只用预报辐照除以 1,000，逐站拟合无截距岭回归，惩罚系数为 1。各新增模型统一跳过训练段前七天，使训练目标日与历史版本对齐，只拟合预报辐照为正的点，其余预测为零。")
    para("M1 将辐照 g、g²、g 与温度的乘积、与日内和年内正余弦的四项交互、与当日均值、峰值和粗糙度的三项交互，以及五点平滑偏差、相邻斜率组成 12 维向量。逐站在训练内标准化。平滑及相邻点都只取当天已给出的预报。")
    para("M1_L2 用平方损失岭回归（alpha=1.0），M1_L1 用无惩罚中位数回归 [3]（alpha=0.0）。下式中 y 是容量归一功率，x 含常数项。两版同时改变损失与正则，差异不能单独归因于损失。")
    eq("β̂ = arg min",msub(" ","β"),"  ",mnary("∑","i=1","n",["|",msub("y","i")," − ",msub("x","i"),"ᵀβ|"]))
    head("4.4　固定预测器，分别加入历史和状态")
    para("M2 用 18 维预报、周期与形态特征，预测 y − g，再加回 g。M2 至 M4 统一采用绝对误差直方图梯度提升，100 轮，学习率 0.07，至多 12 叶，每叶至少 45 点，L2 惩罚 0.1，关闭早停，种子 42。全部新增模型将预测限制在零与容量之间。")
    para("M3 只增加 10 项历史量，包括前一日同刻功率、七天同刻均值和波动、辐照、预报偏差与效率。效率为七天内实测辐照超过 50 W/m² 的归一功率和，除以相应实测辐照除千后的和；分母不超过 10⁻⁶ 时记为缺失。")
    head("4.5　同一发射模型下的两种先验")
    para("借鉴 HMM 前向递推 [6]，逐站对每日预报与实测各自的对数平均辐照 log(1+均值) 和总变差 / (1+辐照和) 建模。每状态用两个对角高斯分量。训练折内全局 EM 迭代 30 轮，方差下限 0.05。K 为 2、3、4 时两版开发均值分别为 3.6080%、3.5226%、3.4779%，故选 4。")
    para("静态版取训练状态占比；滤波版从同一占比开始，只对七日历史逐日前向更新并转移。两版再用当日预报边缘似然更新，将四维后验拼到 M2 特征，各自拟合预测头。训练样本也逐窗重启，平滑后验仅用于训练参数估计。")
    page("第四章　八模型结果与预注册选拔")
    head("4.6　开发均值选出无历史基准 M1_L1")
    scores=pd.read_csv(q/"folds.csv",index_col=0)
    cols=["dev1","dev2","dev3","dev4","dev_mean","replay","public"]
    table(["模型","折 1","折 2","折 3","折 4","开发均值","回放","公开"],
          [[m,*[f"{v:.4f}" for v in scores.loc[cols,m]]] for m in scores.columns],
          [3.7,1.75,1.75,1.75,1.75,2.1,1.8,1.8],9.5,"M1_L1")
    fig(3,"表和图均为 nMAE（%）。回放参与选模，虚线右侧的公开结果仅作复核。")
    head("4.7　同架构消融：历史改变了多少？")
    para("M3 相对 M2 开发均值低 0.0133 pp，仅胜 2/4 折，回放低 0.2851 pp。M4 滤波相对静态开发低 0.0742 pp，胜 3/4 折；回放低 0.000146 pp，通过静态对照，但只胜 6/12 日，日差中位数为 +0.0987 pp。")
    para("回放期三站转移矩阵对角均值为 0.760、0.639、0.738。两版后验的总变差距离 TV 均值为 0.261、0.244、0.287。后验发生变化不等于恢复真实天气状态。",11)
    head("4.8　跨模型选拔：为什么不改用 M3？")
    para("相对 M1_L1，M4 滤波开发低 0.0297 pp、胜 3/4 折，回放却高 0.1163 pp，未通过第二项对照。M3 的回放 2.8525% 和公开 1.7559% 均最低，但开发均值高 0.0627 pp、只胜 2/4 折。两者均未满足全部条件，保留 M1_L1。",11)
    page("第四章　敏感性、公开复核与盲测接口")
    head("4.9　无历史模型的排名对开发折敏感")
    para("M1_L1 相对原版 M0_Ridge 的三站等权胜日数依次为开发 8/16、回放 9/12、公开 1/4。固定 K 依次去掉一折，无历史池的首名依次为 M2、M4 静态、M1_L1、M0_Ridge。定稿仅 1/4 次保住第一。")
    fig(4,"左：B 站功率读左轴、辐照度读右轴。右：有符号偏差取预测减实测，再除容量。")
    head("4.10　回放高误差日与公开站间差异")
    para("B 站 10 月 4 日是定稿在回放期误差最大的站日。日均预报辐照 77.60 W/m²，实测 167.88 W/m²；预测平均功率 1.10 MW，实测 2.41 MW。该日 M1_L1 的 8.7777% 仍低于原版 9.5996%。")
    table(["公开段","原版 nMAE %","定稿 nMAE %","差值 pp","定稿偏差 %"],[
        ["A 站","1.8259","1.7261","−0.0999","+0.3157"],["B 站","2.0220","1.8416","−0.1804","+0.2799"],
        ["C 站","1.6672","2.3726","+0.7054","+2.1474"]],[2.6,3.8,3.8,2.6,3.6])
    para("C 站 3/4 日变差，对等权总分贡献 +0.2351 pp，抵消 A、B 站改善后净增 0.1417 pp。C 站平均偏差由回放 −2.0292%（逐点值 −2.02924954%）转为公开 +2.1474%。156 个预报正辐照点均未触及裁剪边界。公开段以高估为主，四日样本不足以判断长期表现。",11)
    head("4.11　离线接口校验")
    para("fit(train) 仅按传入训练表分站拟合；predict(models, history, forecast) 只读取目标日预报及站点、时间、容量，不更新参数，返回形状 (96,) 的有限 MW 数组。96 例共 9,216 点与冻结预测的最大绝对差约为 3.553 × 10⁻¹⁵ MW。逆序调用各样本，预测结果一致；跨年形状检查通过。原样 run.py 用时 11.87 秒，基线 2.4727% 和 1.8383%，定稿 1.9801%。",11)

def summary():
    page("第五章　总结与参考文献")
    head("5.1　从滚动评测到次日预测")
    para("PVOD 上，AutoRidge 在验证与测试的总体 MAE 均领先。在预报变化小的八个窗口中，重复昨日曲线的平均 MAE 更低，但 RMSE 更高。若将一次较大的预测偏差视为更高代价，两种指标会带来不同选择。")
    para("模拟三站中，七天历史在部分时间段降低了误差，但未达到预设的跨阶段要求。状态滤波使后验发生变化，回放的平均收益却接近零。开发折、模拟回放与公开复核给出的最小误差模型并不相同。")
    para("我们按已确定的规则提交 M1_L1。公开四日的分数高于原岭回归，差异集中在 C 站。正式盲测将以全年数据拟合，随后每站评估 12 个新样本。公开复核无法替代这次评价。")
    head("5.2　方法来源与复现材料")
    para("工作流与基线沿用仓库及学生包；分位数回归和前向滤波分别参考 [3]、[6]。本实验另行设计预报变化分组、同窗配对、历史特征和状态先验对照，并实现时间折表与锁模规则。各成员分工见第 2 页。")
    note("复现入口：q1_q2_pvod/run_pvod.py、analyze.py；q3_experiments/experiment.py、verify.py；Wanxiang_PV_Student/run.py。环境与完整命令见根目录 README.md。")
    head("参考文献")
    refs=[
        "Antonanzas J, Osorio N, Escobar R, Urraca R, Martinez-de-Pison F J, Antonanzas-Torres F. Review of photovoltaic power forecasting. Solar Energy, 2016, 136: 78–111. DOI: 10.1016/j.solener.2016.06.069.",
        "Hyndman R J, Athanasopoulos G. Forecasting: Principles and Practice. 3rd ed. Melbourne: OTexts, 2021. Section 5.2, Some simple forecasting methods.",
        "Koenker R, Bassett G Jr. Regression Quantiles. Econometrica, 1978, 46(1): 33–50. DOI: 10.2307/1913643.",
        "Shenzhen Loop Area Institute. Mingyue Wanxiang: Renewable Energy Forecasting Agent from Model Selection to Long-Term Operation. GitHub, 2026. https://github.com/SLAI-wanxiang-automl/Wanxiang. Commit 065315cc5542dcdc6963332a47c5f21e691dbae8.",
        "Ke G, Meng Q, Finley T, Wang T, Chen W, Ma W, Ye Q, Liu T Y. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems 30, 2017.",
        "Rabiner L R. A tutorial on hidden Markov models and selected applications in speech recognition. Proceedings of the IEEE, 1989, 77(2): 257–286. DOI: 10.1109/5.18626."]
    for i,r in enumerate(refs,1):
        para(f"[{i}]  {r}",10.5,align=Align.LEFT,line=1.15)

def render():
    import win32com.client
    import pymupdf
    pdf=target.with_suffix(".pdf")
    preview=OUT/"page_previews"
    preview.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        copy=Path(tmp)/"report.docx"
        shutil.copyfile(target,copy)
        app=win32com.client.DispatchEx("Kwps.Application")
        opened=app.Documents.Open(str(copy),ReadOnly=True)
        try:
            opened.ExportAsFixedFormat(str(Path(tmp)/"report.pdf"),17)
        finally:
            opened.Close(False)
        shutil.copyfile(Path(tmp)/"report.pdf",pdf)
    with pymupdf.open(pdf) as pages:
        print("Pages:",len(pages))
        assert len(pages)==11, "Check pagination before using this file."
        for i,p in enumerate(pages,1):
            print(i,p.get_text()[:55].strip(),p.get_text()[-45:].strip())
            p.get_pixmap(dpi=150).save(str(preview/f"page_{i:02d}.png"))

if __name__=="__main__":
    cover()
    intro()
    pvod()
    study()
    summary()
    doc.core_properties.author="随机过程课程小组"
    doc.core_properties.last_modified_by="随机过程课程小组"
    doc.core_properties.title=target.stem
    doc.save(target)
    if "--docx-only" not in sys.argv:
        render()
