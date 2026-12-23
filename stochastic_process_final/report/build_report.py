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

def table(headers,rows,widths,size=10.5,highlight=None,pad=None):
    t=doc.add_table(rows=0,cols=len(headers))
    t.autofit=False
    for col,w in zip(t.columns,widths):
        col.width=Cm(16.4*w/sum(widths))
    border=xml("tblBorders")
    for side in ["top","bottom","insideH","insideV","left","right"]:
        border.append(xml(side,val="single" if side in ["top","bottom"] else "nil",sz=11,color=navy))
    t._tbl.tblPr.append(border)
    cell_pad=(1.5 if len(headers)==8 else 3) if pad is None else pad
    for i,row in enumerate([headers,*rows]):
        cells=t.add_row().cells
        for j,(c,v,w) in enumerate(zip(cells,row,widths)):
            c.width=Cm(16.4*w/sum(widths))
            p=fmt(c.paragraphs[0],Align.LEFT if j==0 or len(headers)==2 else center,cell_pad,cell_pad,1.08)
            hot=highlight is not None and row[0]==highlight
            text(p,v,size,accent if hot else navy if not i else ink,not i or hot)
            if i==0:
                b=xml("tcBorders")
                b.append(xml("bottom",val="single",sz=6,color=muted))
                c._tc.get_or_add_tcPr().append(b)
    fmt(doc.add_paragraph(),center,0,0,Pt(3 if pad is not None else 6))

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
    para("小组 GitHub 账号："+team["github"],12,ink,after=6,align=center)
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
        ["小组 GitHub 账号",team["github"]],["Fork 仓库地址",team["fork"]],
        ["小组成员与学号",team["members"]],["具体分工",team["contribution"]],
        ["汇报日期",team["date"]]],[4.5,12])
    head("摘要")
    para("同一场站昨天的功率曲线能为今天提供多少信息？在 PVOD 的 32 个测试窗中，AutoRidge 的平均绝对误差比重复昨日曲线低 6.0%。按预报辐照变化分组后，小变化组的平均绝对误差反而由昨日曲线领先，但全天 RMSE 仍由 AutoRidge 领先。")
    para("第三题在零旧代码导入、严禁读取 12 月数据的 1–11 月内部验证下从零重做，最终按预注册六道硬门槛与平局规则锁定纯生成式 A2（HMM3_D4_GlobalWiener，零树模型）：表 A 2.7651%，B1/B2 为 2.8661%/2.3970%，7/7 折胜 B1_Ridge 与 B3_F_Only。12 月仅作唯一一次未改 run.py 工程终检（1.9778%），正式盲测未知。")
    note("关键词：离散时间随机过程；滚动评测；光伏功率；热物理转换律；隐马尔可夫模型；维纳收缩")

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

def study_legacy():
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
    para("fit(train) 仅按传入训练表分站拟合；predict(models, history, forecast) 读取七天历史与目标日预报，不读取当日实测，返回形状 (96,) 的有限 MW 数组。锁文件覆盖 159 个站点-日期（53 日），最大绝对差约为 1.599 × 10⁻¹⁴ MW。逆序调用各样本，预测结果一致；全年工程验收与 C6 公开复核结果见 v3 Stage 2 记录。",11)

def summary_legacy():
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

def study_agy():
    """Four Q3 report pages for the locked generative A2 delivery."""
    s = json.loads((ROOT / "q3_hmm/summary.json").read_text(encoding="utf-8"))
    d = json.loads((ROOT / "q3_hmm/decision.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "q3_hmm/stage2_lock.json").read_text(encoding="utf-8"))
    b_def = json.loads((ROOT / "q3_hmm/stage2_2b_default.json").read_text(encoding="utf-8"))
    b_sgl = json.loads((ROOT / "q3_hmm/stage2_2b_single.json").read_text(encoding="utf-8"))
    res = json.loads((ROOT / "q3_hmm/stage2_result.json").read_text(encoding="utf-8"))

    ta = s["table_a_summary"]
    b1 = s["b1_12d_summary"]
    b2 = s["b2_89d_summary"]
    dec = res["december_public_check"]
    pa = s["pairwise_attributions"]

    # Page 7: Framework, physics, HMM, and exact causal formulation
    page("第四章　第三题：纯生成式 HMM 与维纳收缩建模")
    head("4.1　信息边界与从零法医级诊断发现")
    para("学生包模拟 2025 年 A/B/C 三站（装机 8、15、25 MW）共 105,120 行。每个测试样本仅提供同站过去 7 天观测 H（672×8）与目标日气象预报 F（96×5，仅含 nwp_ghi、nwp_temp），一次输出 96 点功率。全部开发与筛选严格限定在 2025-01-01 至 11-29 白名单字节区间（三站各 31,968 行，零 12 月读取），并采用纯 CPU 依赖 numpy、pandas、scipy、sklearn。")
    para("1–11 月从零诊断揭示四项数据生成规律：① 标准 3 参数光伏电池热物理律在实测气象下均值 nMAE 仅 0.3066%（R² = 0.9988），与 5/7 参数持平，零削峰、日照边界 333/333 天同步；② 扣除日均后的日内波形偏离相关 r = +0.417，相位峰严格在 τ = 0，存在同单位 W/m² 维纳收缩空间；③ 严格独立三站日序列支持一阶 3 态 HMM（二阶检验 G² = 11.45, p = 0.491；BIC 偏好共享转移优于分站转移 80.1）；④ 控制当日全部 F 后，NWP 误差自身几乎无记忆（AC1 = 0.047），强信号源自昨日天气态延续（偏相关 +0.390）。")
    head("4.2　标准化三态共享 HMM 与 1 参因果维纳收缩（A2）")
    para("为消除日晴空指数与爬坡特征间近百倍方差差（避免未标准化正则压聋爬坡通道），在 EM 前严格用训练折均值/标准差对四维观测 D4 = [k_day_lmd, ramp_lmd_norm, k_day_nwp, ramp_nwp_norm] 做 z-score 标准化，并在三条独立站点序列上跑 30 轮共享参数 Baum–Welch [6]（协方差加 10⁻²I，转移平滑 +0.1）。目标日推理仅执行 7 步因果前向滤波并结合当日 2 维 NWP 边缘似然得后验权重 w_k，反变换回原始尺度解析求 3 分量高斯混合条件中位数 k_bayes_med [3]。")
    eq(msub("Ĝ","blend"),"(t) = α·",msub("G","scale"),"(t) + (1 − α)·",msub("G","smooth"),"(t),   P̂(t) = ",msub("P","phys,3p"),"(",msub("Ĝ","blend"),", T_nwp)")
    para("其中 G_scale(t) = clip(k_bayes_med / max(k_day_nwp, 0.15), 0.35, 2.2)·nwp_ghi(t)，G_smooth(t) = k_bayes_med·G_clear(t)，α_global 在训练折内（day ≥ 7）用同一前向滤波因果拟合，最小化功率域全槽等权 nMAE。A2 的严谨定义是“拟合 HMM 后验下 k_day 条件中位数经线性维纳收缩与热物理映射得到的纯生成式预测”，不宣称“功率槽级精确 L1 贝叶斯最优”。", 10.5)
    table(["模型分层","关键机制与设计边界","参数/依赖"],[
        ["基准 B0–B3","B0 昨日同刻；B1 官方岭回归；B2 3p 热物理；B3 零历史池化 HGBDT","无历史 / 零 HMM"],
        ["候选 A1–A3","A1 纯缩放 (α=1)；A2 1 参全局维纳；A3 3 档 k_day_nwp 维纳","纯生成式，零树模型"],
        ["候选 A4–A6","A4 = 0.5·A2+0.5·T_pool；A5/A6 为与零 HMM 池化 T/L 三元等权","监督层禁入 HMM"],
    ],[2.8,9.8,3.8],9.0,"候选 A1–A3")

    # Page 8: Main comparison tables + Figure 3
    page("第四章（续）　预注册结果、配对归因与零结论披露")
    head("4.3　双表三指标横评（1–11 月内部验证，六道硬门槛全过）")
    para("表 A 为 F1–F7 密集因果扩窗（2025-04-20 起每 32 天一折、评测 25 日，共 175 日 / 525 例）；表 B 复用 F5 单次冻结模型（训练止于 08-25），分报 B1_12d（12 日）与 B2_89d（89 日）。A1–A6 全部 6/6 通过六道硬门槛；表 A 上 A2（2.765065%）与 A3（2.765103%）仅差 0.000038 pp < 0.005 pp，按平局规则（B1 更低且 1 参更简洁）锁定 A2。", 10.3)
    show_models = [
        ("B1_Ridge","基准"),("B2_PhysOnly","基准"),("B3_F_Only","基准"),
        ("Diag_T_pool","诊断"),("Diag_Alpha05","诊断"),("A1","消融"),
        ("A2","锁定"),("A3","候选"),("A4","候选"),("A5","候选"),("Diag_StateWiener","诊断"),
    ]
    rows = []
    for m, role in show_models:
        rows.append([
            m, role,
            f"{ta[m]['nMAE_pct']:.4f}",
            f"{ta[m]['daytime_nMAE_pct']:.4f}",
            f"{b1[m]['nMAE_pct']:.4f}",
            f"{b2[m]['nMAE_pct']:.4f}",
            f"{ta[m]['nMAE_pct'] - ta['B1_Ridge']['nMAE_pct']:+.4f}",
            f"{b2[m]['daily_sum_power_mae_mw']:.2f}",
        ])
    table(["模型","角色","表 A %","日间 %","B1_12d %","B2_89d %","ΔB1 (pp)","B2 MW"], rows,
          [3.15,1.2,1.8,1.8,1.95,1.95,2.05,1.8], 8.2, "A2", pad=1.0)
    fig(3, "左：1–11 月三表 nMAE（含夜间）；右：7 组配对净效应与 95% 同步块自助区间。", 14.3)
    head("4.4　7 组配对净效应归因（严格区分已证实与零结论）")
    prows = []
    verdicts = {
        "A2 - A1": "62.75% 源自 F4；B1/B2 持平",
        "A2 - Diag_Alpha05": "显著优于中性 0.5",
        "A3 - A2": "跨 0，未证实/零结论",
        "A3 - Diag_StateWiener": "跨 0，未证实/零结论",
        "A5 - Diag_Blend_A1_TL": "融合内保留微弱表 A 增益",
        "A6 - A5": "跨 0，未证实/零结论",
        "A5 - Diag_T_pool": "表 A/B2 胜；B1 偏弱",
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
    table(["配对（LHS − RHS）","表 A pp","95% 百分位 CI","B1 / B2 pp","胜折","归因边界"], prows,
          [3.55,1.75,3.25,2.65,1.1,4.1], 8.0, "A2 - A1", pad=1.0)
    para("口径声明：1–11 月已用于 Step 1 EDA 与此前探索，U_bonf / U_sim < 0（A2: −0.0504 / −0.0732 pp）仅作内部筛选判据，不作盲测 FWER 担保。", 9.2, muted, after=2, line=1.15)

    # Page 9: Figure 4 + A2 vs A4 trade-off + alpha_global drift + Dec check
    page("第四章（续）　诊断、跨季漂移与 A2 / A4 权衡")
    fig(4, "365 天 HMM 转移矩阵、F1–F7 逐折曲线、12 月单次工程终检、α_global 轨迹及 B2_89d 秋末月度漂移偏差。", 16.0)
    head("4.5　A2 − A1 集中性、A2 vs A4 季节权衡与 α_global 漂移")
    para("第一，7 折 A2 − A1 差值之和为 −0.089463 pp，其中仅 F4（8 月，−0.0561 pp）就占 62.75%；而在单次冻结秋窗中，A2 反而略逊纯缩放 A1（B1 +0.0021 pp、B2 +0.0006 pp）。故报告不夸大全局维纳收缩的跨季节稳定性，始终保留 A1 作为精确消融对照。第二，A2 与 A4（0.5·A2+0.5·T_pool）存在清晰的季节/站点权衡（下表）；按预注册纪律不因 B1/B2/F7 见分改选 A4。第三，α_global 从 F1–F2（0.90）滑至 F6（0.60），但补入 11 月（333 天）与 12 月（365 天）后回升至 0.75、0.85，说明夏秋与冬季晴空对 G_scale 保真度需求不同，存在单一全局权重的跨季漂移风险。", 10.0)
    f_a2 = s["fold_scores_nMAE_pct"]
    t_trade = [
        ["表 A（175 日）", f"{ta['A2']['nMAE_pct']:.4f}", f"{ta['A4']['nMAE_pct']:.4f}", f"{ta['A4']['nMAE_pct']-ta['A2']['nMAE_pct']:+.4f}", "A2 优（C 站显著）"],
        ["F1 / F5 / F7", f"{f_a2['F1']['A2']:.3f} / {f_a2['F5']['A2']:.3f} / {f_a2['F7']['A2']:.3f}",
         f"{f_a2['F1']['A4']:.3f} / {f_a2['F5']['A4']:.3f} / {f_a2['F7']['A4']:.3f}", "−0.108/−0.073/−0.036", "A4 均占优"],
        ["B1_12d / B2_89d", f"{b1['A2']['nMAE_pct']:.4f} / {b2['A2']['nMAE_pct']:.4f}",
         f"{b1['A4']['nMAE_pct']:.4f} / {b2['A4']['nMAE_pct']:.4f}", "−0.1731 / −0.0255", "A4 优（B1 C 站偏弱）"],
        ["M10–M11 偏置 %", "−0.3004", "−0.4235", "−0.1231", "A2 秋末负偏更小"],
    ]
    table(["切片","A2（锁定）","A4（混合）","A4 − A2 pp","权衡要点"], t_trade, [3.0,3.2,3.2,3.2,3.8], 8.8, "表 A（175 日）")
    head("4.6　唯一一次 12 月沙箱 run.py 工程终检（非盲测）")
    ss = dec["site_summary"]
    para(f"锁模与 365 天工程验收全过后，仅在独立沙箱运行一次未改 run.py：stdout 精确输出 SeasonalNaive validation nMAE = 2.4727%、solution validation nMAE = {dec['solution_mean_nMAE_pct']:.4f}%（A 站 {ss['A']['solution_nMAE_pct']:.4f}% vs Naive {ss['A']['naive_nMAE_pct']:.4f}%；B 站 {ss['B']['solution_nMAE_pct']:.4f}% vs {ss['B']['naive_nMAE_pct']:.4f}%；C 站 {ss['C']['solution_nMAE_pct']:.4f}% vs {ss['C']['naive_nMAE_pct']:.4f}%）。误差主要源于 12-07 的 B/C 站正偏（+4.58% / +5.15%）。该 12 例属已接触数据，仅作工程终检，不参与调参或改选，正式盲测仍未知。", 9.9)

    # Page 10: Complete audit & reproducibility table
    page("第四章（续）　数学硬审计、工程验收与接口合规")
    head("4.7　防泄漏与数学健康硬审计（全部原样通过）")
    ha = b_def["hmm_audit"]
    aud_rows = [
        ["12 月零读取边界", "Stage 1/2A 仅读 1–11 月白名单字节区间（max_time = 2025-11-29 23:45），december_rows_read = false"],
        ["标准化 hmm_audit", f"7/7 折及 365 天全过；365d 态占比 {[round(v,3) for v in ha['overall_share']]}，未正则 min_eig={ha['raw_min_eig']:.5f} (>10⁻³)，cond={ha['raw_max_cond']:.1f} (≤10³)"],
        ["P_phys_3p 单调复验", "21/21 折站组与 365 天 3 站初始违背 0、回退 0、最终违背 0（最小导数 ≥ 0.610）"],
        ["夜间置零与裁剪", "表 A 23,885 / B1 1,843 / B2 13,683 槽全 17 模型严格 0.0 MW；A1–A6 零裁剪触边"],
        ["目标日突变零泄漏", "F7 day=320 篡改 lmd_ghi/lmd_temp/power_mw 并重算 d4 与 z_by_site，三站最大差均 0.0 MW"],
        ["F5 共同 25 日同步", "表 A F5 与表 B2 共同 25 日逐点最大差 0.0 MW (≤10⁻¹² MW)；F6∪F7 漂移 +0.0084 pp"],
        ["Stage 2 全量等价", f"表 A 525 例 (50,400 点) 与 B2 267 例 (25,632 点) 最大差 {lock['overall_max_abs_diff_mw']:.3e} MW (≤10⁻⁹ MW)"],
        ["权重高原护栏", "A4 三组权重与 A5/A6 四组对称权重在 A/B1/B2 全部优于 B1_Ridge、B3_F_Only 及表 A T_pool"],
    ]
    table(["审计项目","实测证据与阈值判定"], aud_rows, [4.0, 12.4], 8.7, pad=1.3)

    head("4.8　全年 365 天独立子进程工程硬验收与哈希锁")
    eng_rows = [
        ["交付文件 SHA-256", f"solution.py / solution_hmm.py = {lock['solution_sha256'][:16]}…（逐字节一致）"],
        ["受保护原件 SHA-256", "run.py = 707fcc7c…；train.csv = 31688eb5…（零变动）"],
        ["全年默认 BLAS 环境", f"fit = {b_def['fit_seconds']:.2f} s + 36×predict = {b_def['predict_36_seconds']:.2f} s = {b_def['total_seconds']:.2f} s (≤ 30.0 s)"],
        ["全年单线程 BLAS 环境", f"fit = {b_sgl['fit_seconds']:.2f} s + 36×predict = {b_sgl['predict_36_seconds']:.2f} s = {b_sgl['total_seconds']:.2f} s (≤ 30.0 s)"],
        ["接口与无状态约束", "严格 5 列 forecast、8 列 history；零磁盘 I/O；打乱行序与逆序调用差均为 0.0 MW"],
        ["静态依赖安全扫描", "纯 numpy / pandas / scipy / sklearn；零旧 q3_* 导入；零外部 boosting 或网络调用"],
    ]
    table(["验收维度","实测结果"], eng_rows, [4.3, 12.1], 8.7, pad=1.3)

    head("4.9　12 月单次工程终检逐例明细（12 例，仅供审计留痕）")
    crows = []
    for c in dec["cases"]:
        crows.append([c["case_id"], c["date"], f"{c['naive_nMAE_pct']:.4f}", f"{c['solution_nMAE_pct']:.4f}", f"{c['signed_bias_pct']:+.4f}"])
    # Display as 2-column compact 6-row table to fit cleanly on page 10
    compact = []
    for i in range(6):
        l, r = crows[i], crows[i + 6]
        compact.append([l[0], l[1][5:], l[2], l[3], l[4], r[0], r[1][5:], r[2], r[3], r[4]])
    table(["例","日期","Naive","A2 %","偏差 %","例","日期","Naive","A2 %","偏差 %"],
          compact, [1.1,1.3,1.5,1.5,1.8,1.1,1.3,1.5,1.5,1.8], 8.2, pad=1.1)
    para("最终说明：A2 向量化实现将全年 fit + 36×predict 压缩至 ~11 s（留近 2.7× 余量）。因 1–11 月为复用内部验证、12 月仅 4 日 12 例已接触数据，正式冬季盲测泛化性能仍属未知；历史目录仅作只读留档。", 9.4, after=2, line=1.18)


def summary_agy():
    page("第五章　总结与参考文献")
    head("5.1　三题结论闭环")
    para("第一、二题（PVOD 路线 B）：AutoRidge 在验证与测试总体 MAE 均领先（测试 MAE 较 SeasonalNaive 降 6.0%）；按预报辐照变化分组后，小变化 8 窗平均 MAE 反转由昨日曲线领先，但全天 RMSE 仍由 AutoRidge 领先（0.299542 对 0.311156）。AutoLGBM 仅代表本次流水线配置，负值置零（0.841281）只作事后复算。")
    para("第三题（自主从零建模与验证）：基于 3 参数热物理律、天文晴空去趋势、标准化 D4 三态共享一阶 HMM 7 日因果滤波与功率域 1 参维纳收缩，按预注册六道硬门槛与平局规则锁定纯生成式 A2（零树模型）。表 A 2.7651%（7/7 折胜 B1_Ridge −0.4837 pp、胜 B3_F_Only −0.2326 pp）、B1 2.8661%、B2 2.3970%；全年双环境耗时 10.90 / 11.07 s；12 月单次工程终检 1.9778%（较 SeasonalNaive 2.4727% 降 −0.4949 pp）。")
    head("5.2　边界披露与后续实验")
    para("本文严格遵守四项诚实边界：① A2 − A1 的表 A 净降（−0.0128 pp）有 62.75% 来自单折 F4，冻结秋窗基本持平；② A3、StateWiener 及 A6 − A5 均跨 0，未证实 3 档维纳增量；③ A4 在 F1/F5/F7/B1/B2 数值更低，但在预注册下保留 A2（秋末 M10–M11 负偏更小）；④ α_global 呈现夏秋下滑、秋冬回升（0.90 → 0.60 → 0.85），后续可在新预注册冬季盲测上检验随季节因果滚动更新 α 或 A2/A4 自适应加权。")
    note("复现入口：q1_q2_pvod/run_pvod.py、analyze.py；q3_hmm/eda_stochastic.py、run_experiments.py、verify_solution.py、make_figures.py；Wanxiang_PV_Student/run.py。完整命令见 README.md。")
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
        para(f"[{i}]  {r}", 10.0, align=Align.LEFT, line=1.15)


def study_p3():
    """Build the final four Q3 pages for the locked v4.1 P3 delivery."""
    s=json.loads((ROOT/"q3_v4_1/v41_summary.json").read_text(encoding="utf-8"))
    r=json.loads((ROOT/"q3_v4_1/v41_stage2_result.json").read_text(encoding="utf-8"))
    lock=json.loads((ROOT/"q3_v4_1/v41_stage2_lock.json").read_text(encoding="utf-8"))
    a=s["table_A"]["scores"]
    b1=s["table_B"]["B1_12d"]["scores"]
    b2=s["table_B"]["B2_all89"]["scores"]
    page("第四章　第三题：从 v2 消融到 v4.1 纯因果 P3")
    head("4.1　演进脉络与信息边界")
    para("Q3 保留 v2 的 M1_L1 受控消融记录，再经过 v3 的物理残差候选与 v4 的三态 HMM/X5 因果审计，最终锁定 v4.1 纯因果零回填三元融合 P3。1–11 月白名单范围止于 2025-11-29 23:45，未覆盖冬季；12 月 4 日 12 例只作工程终检参照，不能用于改选。")
    table(["阶段","核心机制","结论"],[
        ["v2 / M1_L1","F-only 中位数回归","保留为历史基线与消融对照"],
        ["v3 / C6","分站线性 + 分站浅树等权","首次完成五道门槛与锁模审计"],
        ["v4","三态 HMM、后验信息量、X5 前缀因果审计","监督层回填路径熔断，保留严格因果路线"],
        ["v4.1 / P3","G0 + T0 + L0 的固定三元等权","唯一候选通过六道门槛"],
    ],[3.0,5.7,7.7],9.5)
    para("G0 的表述严格限定为“拟合三态 HMM 后验下的 k_day 条件中位数物理映射”，不是槽级功率精确 L1 最优。L0 是按预注册等权纳入的第三个异构预测器。")
    fig(3,"v2 → v3 C6 → v4 HMM/X5 熔断 → v4.1 P3；橙色为最终锁定 P3。",12.6)

    page("第四章（续）　P3 结果、双口径与漂移")
    head("4.2　表 A、B1、B2 及正辐照日间子集")
    rows=[]
    for name in ["M1_L1","C6","T0_Alone","L0_Alone","P1","P2","P3"]:
        rows.append([name,f"{(v3 if False else (a if name in a else {})).get(name, 0):.4f}",
                     f"{b1.get(name, 0):.4f}",f"{b2.get(name, 0):.4f}",
                     "锁定" if name=="P3" else "对照"])
    rows = [
        ["C6",f"{a['C6']:.4f}",f"{b1['C6']:.4f}",f"{b2['C6']:.4f}","v3 基线"],
        ["P1",f"{a['P1']:.4f}",f"{b1['P1']:.4f}",f"{b2['P1']:.4f}","诊断"],
        ["P2",f"{a['P2']:.4f}",f"{b1['P2']:.4f}",f"{b2['P2']:.4f}","诊断"],
        ["P3",f"{a['P3']:.4f}",f"{b1['P3']:.4f}",f"{b2['P3']:.4f}","唯一锁定"],
        ["正辐照 P3",f"{s['table_A']['daytime_scores']['P3']:.4f}",
         f"{s['table_B']['B1_12d']['daytime_scores']['P3']:.4f}",
         f"{s['table_B']['B2_all89']['daytime_scores']['P3']:.4f}","nMAE"],
    ]
    table(["模型","表 A / 175 日","B1 / 12 日","B2 / 89 日","口径"],rows,
          [3.0,3.2,3.2,3.2,2.8],9.5,"P3")
    para(f"P3 的表 A、B1、B2 分别为 {a['P3']:.4f}%、{b1['P3']:.4f}%、{b2['P3']:.4f}%，相对 C6 的表 A 改善为 {a['P3']-a['C6']:+.4f} pp。正辐照日间子集同步优于 C6，说明增益不是由夜间置零单独造成。")
    d=lock["drift_common75"]["P3"]
    table(["审计","数值","结论"],[
        ["F5 共同 25 日逐点差",f"{d['F5_common25_max_abs_point_diff_MW']:.1f} MW","通过"],
        ["F6∪F7 冻结均值",f"{d['F6_F7_frozen_mean_nMAE_percent']:.4f}%","50 日"],
        ["F6∪F7 重拟合均值",f"{d['F6_F7_refit_mean_nMAE_percent']:.4f}%","50 日"],
        ["冻结 − 重拟合",f"{d['F6_F7_frozen_minus_refit_pp']:+.4f} pp","漂移降约 59%"],
    ],[5.0,4.0,6.4],9.5,"冻结 − 重拟合")

    page("第四章（续）　工程终检、风险与审计")
    head("4.3　唯一一次公开工程终检")
    para("锁模后仅运行一次未修改的 run.py，stdout 精确为 SeasonalNaive validation nMAE = 2.4727% 和 solution validation nMAE = 1.8139%。该结果高于 C6 的 1.7658%，但优于原版公开基线 1.8383%；它只证明接口工程可运行，不参与模型改选，正式盲测仍未知。")
    table(["检查","结果"],[
        ["solution.py","P3 锁定源码 SHA-256 0c67a703…"],
        ["全年默认环境","fit + 36×predict = 14.70 s"],
        ["全年单线程环境","fit + 36×predict = 14.76 s"],
        ["接口","36/36 shape=(96,)，有限值，容量边界内"],
        ["夜间与逆序","nwp_ghi ≤ 0 严格置零；逆序逐点差 0.0 MW"],
    ],[5.0,11.4],10)
    head("4.4　仍需公开的风险边界")
    para("B2 A 站相对 C6 的恶化为 +0.0244 pp，距离 +0.0300 pp 护栏仅余 0.0056 pp；L0_Alone 在 B2 比 C6 高 +0.0418 pp，因此 L0 不能被单独解释为更强模型。1–11 月经过多轮复用但未覆盖冬季，P3 的正式盲测表现仍不能从公开段外推。")
    fig(4,"P3 工程终检与站点边界；右侧保留原版与旧基线偏差作参照。",12.6)

    page("第四章（续）　可复现性、v5 止损与门禁")
    head("4.5　可复现性与零泄漏审计")
    para("P3 只依赖 numpy、pandas、scipy、sklearn；fit(train) 不写磁盘，predict(models, history, forecast) 只读取七天 history 与次日 forecast，不读取目标日 lmd_* 或 power_mw。三站独立 HMM、零泄漏突变审计、逐点锚定、夜间置零、全参数有限性和单调性检查均通过。")
    table(["门禁","结果"],[
        ["逐点等价","表 A 50,400 点、B2 25,632 点最大差 5.329×10⁻¹⁵ MW"],
        ["G0 / T0 锚定","均为 0.0 MW 最大差"],
        ["六道门槛","P3 全部通过，唯一 eligible = P3"],
        ["高原护栏","P2 三组、P3 四组固定权重均通过"],
        ["复核包","不含 train.csv、stage2_public_sandbox、压缩包、凭据"],
    ],[5.0,11.4],10)
    para("v5 摸底后止损：3/5/9 槽平滑使 B2 单调恶化；半池化增益小于 0.04 pp 且全分站路线在 B1/B2 反转；同 25 日 K=4 仅改善 0.0115 pp。由此停止无效内卷，保留 P3 作为当前正式候选。")
    para("最终结论是：在预注册门槛、1–11 月防泄漏边界和当前工程预算内，冻结 v4.1 P3，而不是对正式盲测做保证。")


def study():
    """Q3 report pages for the locked, post-bugfix C6 delivery."""
    v3=json.loads((ROOT/"q3_boost/v3_summary.json").read_text(encoding="utf-8"))
    v3_decision=json.loads((ROOT/"q3_boost/v3_decision.json").read_text(encoding="utf-8"))
    stage2=json.loads((ROOT/"q3_boost/v3_stage2_result.json").read_text(encoding="utf-8"))
    page("第四章　第三题：从 M1_L1 到 v3 C6 的防泄漏升级")
    head("4.1　先保留旧消融，再引入物理与随机结构诊断")
    para("旧版本在 M0–M4 的同窗对照中保留 M1_L1：它是开发折中无历史模型中的预注册定稿。Step 1 只使用 2025 年 1 月 1 日至 11 月 29 日的数据，未覆盖冬季，也不读取 12 月任何行。实测气象→功率模型误差约为 0.325%（不同窗口不可直接相减）；NWP 辐照斜率约为 0.86–0.88；日晴空指数 k_t 的滞后相关逐级衰减。上述诊断用于固定特征和门禁，不把诊断结果当作盲测证据。")
    table(["阶段","数据/模型","结论"],[
        ["v2 受控消融","M0–M4；M1_L1 为旧定稿","M3 回放低 0.2851 pp，但开发仅胜 2/4 折"],
        ["Step 1 诊断","实测气象、NWP 误差、k_t lag","固定包络、样条节点和物理残差特征"],
        ["v3 候选池","C1–C6；D1–D6 仅作诊断","C6 固定为 0.5×C2 + 0.5×C5"],
    ],[3.2,6.0,7.2],9.5)
    para("五道硬门槛使用冻结的连续 7 日块重采样、B1 原始双精度比较、B2 全期与同日漂移分开报告，以及复杂度和接口审计。C6 的结果必须表述为“修复已过审契约后的首次有效实现”，不能写成自然涨点。",11)
    head("4.2　v3 表 A、B1、B2 与 Bugfix 留痕")
    rows=[]
    for name in ["C1","C2","C3","C4","C5","C6"]:
        rows.append([name,f"{v3['table_A']['scores'][name]:.4f}",f"{v3['table_B']['B1_12d'][name]:.4f}",
                     f"{v3['table_B']['B2_all89'][name]:.4f}","过线" if v3_decision["gates"][name]["all_five"] else "未过"])
    rows.append(["M1_L1",f"{v3['table_A']['scores']['M1_L1']:.4f}",f"{v3['table_B']['B1_12d']['M1_L1']:.4f}",
                 f"{v3['table_B']['B2_all89']['M1_L1']:.4f}","旧定稿"])
    table(["候选","表 A / 175 日","B1 / 12 日","B2 / 89 日","门禁"],rows,[2.4,3.2,3.2,3.2,2.4],9.5,"C6")
    fig(3,"v2 受控消融 → Step 1 诊断后 v3 六候选；橙色为最终冻结 C6。",12.6)

    page("第四章（续）　C6 的固定结构、公开复核与工程边界")
    head("4.3　固定融合不依赖 12 月结果")
    para("C6 由分站物理残差 L1 线性模型 C2 与分站物理残差 L1 树模型 C5 等权组成。等权在候选定义时固定，未使用外折或公开段调权。表 A 为 1–11 月内部筛选区间，未覆盖冬季；其 7/7 折全胜和 2.9134% 只能说明冻结契约下的内部结果，不能宣称正式盲测必然胜出。")
    table(["证据","数值","解释"],[
        ["表 A","2.9134%","较旧 M1_L1 降 −0.3188 pp；7/7 折全胜"],
        ["B1","2.8817%","F5 单次冻结 12 日；旧定稿 2.9905%"],
        ["B2_all89","2.4642%","F5 单次冻结 89 日；旧定稿 2.5749%"],
        ["F6∪F7 漂移","+0.0127 pp","C6 冻结减重拟合的同日 50 日差"],
    ],[4.0,3.2,9.6],10,"C6")
    head("4.4　12 月唯一一次公开复核与站间边界")
    para(f"仅在锁模后运行一次未修改的 run.py，SeasonalNaive validation nMAE = 2.4727%，solution validation nMAE = 1.7658%。C6 分站为 A 1.7239%、B 1.4587%、C 2.1148%。C 站仍高于原版 M0_Ridge 的 1.6672%，但较旧 M1_L1 的 2.3726% 降低 −0.2578 pp；公开结果不参与改选，正式盲测结果未知。")
    table(["站点","C6 nMAE %","原版 M0_Ridge %","C6 − M1_L1"],[
        ["A","1.7239","1.8259","−0.0022 pp"],
        ["B","1.4587","2.0220","−0.3829 pp"],
        ["C","2.1148","1.6672","−0.2578 pp"],
    ],[3.2,4.0,5.0,4.2],10,"C")
    head("4.5　接口与耗时硬验收")
    para("全年 365 天 fit 加 36 个互不重叠样本预测：单线程总墙钟 18.31 s，默认环境 21.21 s；独立复测默认环境 23.32 s，均不超过 30 s。36/36 输出为 (96,) 有限 MW 数组，满足容量边界和 nwp_ghi ≤ 0 严格置零；输入副本未改写，逆序调用逐点差为 0.0 MW。")

    page("第四章（续）　合规复现与结论边界")
    head("4.6　Bugfix 前后必须同时留痕")
    para("首跑记录保留在 v3_summary_buggy_backup.json 与 v3_decision_buggy_backup.json。首跑曾因夜间置零和 delta 契约实现错误而失真；修正后仅按已批准契约重跑，未改变候选池、五道门槛、超参数、样条节点、求解器、等权规则或 12 月读取边界。因此正文报告的是修复后的首次有效实现，并把首跑备份作为审计证据，而不是把前后差异解释为模型自然改进。")
    head("4.7　复现与研究边界")
    para("正式交付的 solution.py 与锁定候选逐字节一致；run.py 和 train.csv 未改动。Fork 仓库中的代码、冻结 JSON、图表、报告和 15 页演示文稿均排除 train.csv、stage2_public_sandbox、压缩包、并行 _agy 图件和任何凭据。1–11 月未覆盖冬季，12 月只有 4 个预测日、12 个样本，公开结果不参与选模；因此最终结论是“在预注册硬门槛和当前工程预算内冻结 C6”，而不是对正式盲测的保证。")
    table(["交付物","验收摘要"],[
        ["solution.py","SHA-256 = 3c98ad4052a65a004a672903f1b6ad0cdd48d35ea4a696446a7597cdfb81d323"],
        ["run.py","原版哈希保留；stdout 精确为 2.4727% / 1.7658%"],
        ["WPS / PPTX","15 页；P01–P14 备注合计 420 s；P15 不计时"],
        ["复核包","CRC 通过；不含 train.csv 与 stage2_public_sandbox"],
    ],[4.0,12.4],10)
    page("第四章（续）　五道门槛与同日漂移审计")
    head("4.8　上界方向、近似平局与候选池")
    para("候选池严格为 C1–C6，D1–D6 只作诊断。每折从合法连续 7 日块重采样 2000 次，单侧 Bonferroni 上界和同时上界均按“真值 − 估计值”方向计算；门槛同时要求表 A 差值不高于 −0.25 pp、两个上界均小于 0。通过者再按 CV_dense、B1 原始全精度值和复杂度规则确定唯一冻结候选，不能用四舍五入后的 2.990453% 代替全精度比较。")
    table(["候选","表 A 差值 pp","Bonf 上界 pp","同时上界 pp","五门槛"],[
        ["C1","−0.2009","−0.0462","−0.0144","否"],
        ["C2","−0.2620","−0.0468","−0.0755","是"],
        ["C3","−0.2494","−0.0239","−0.0629","否"],
        ["C4","−0.2831","−0.0680","−0.0966","是"],
        ["C5","−0.2271","+0.0094","−0.0406","否"],
        ["C6","−0.3188","−0.0938","−0.1323","是"],
    ],[2.5,3.3,3.3,3.3,3.0],9.5,"C6")
    head("4.9　包络与物理单调性")
    para("天文包络先截断负余弦再取幂，固定 g 折点 0.20/0.45/0.70 和 k_nwp 折点 0.40/0.75；P_phys 仅使用 g、g×(T−25)、g²、g×sin(clock)、g×cos(clock)。每折均在 5 个温度与 96 个时刻的两端点复验偏导非负，回退后违背计数为 0。")
    head("4.10　学生包接口验收")
    para("solution.py 只实现 fit(train) 与 predict(model, history, forecast)，不写磁盘、不读取跨样本状态、不修改输入副本。全年 365 天的默认环境和单线程环境均通过 30 s 门槛；36 个样本逐一检查 shape、有限值、容量上下界、夜间置零和逆序一致性。")
    table(["检查","结果"],[
        ["候选与锁文件","C6 哈希 3c98ad40…；1–11 月逐点等价最大差 1.599×10⁻¹⁴ MW"],
        ["默认环境","fit 20.81 s；36×predict 0.40 s；总计 21.21 s"],
        ["单线程环境","fit 18.10 s；36×predict 0.21 s；总计 18.31 s"],
        ["独立复测","默认总计 23.32 s；逆序最大差 0.0 MW"],
        ["输出约束","36/36 shape=(96,)；有限；容量边界内；夜间严格为 0"],
    ],[4.0,12.4],10)

def summary_p3():
    page("第五章　总结与参考文献")
    head("5.1　三题结论闭环")
    para("Q1/Q2 建立了固定滚动评测与场景分层基线。Q3 沿 v2 M1_L1 → v3 C6 → v4 HMM/X5 因果熔断 → v4.1 P3 的路径推进，最终以三态 HMM 后验下的 k_day 条件中位数物理映射、日照段 HGBDT 与第三个异构 L1 预测器做固定三元等权融合。")
    para("P3 在表 A、B1、B2 分别达到 2.8090%、2.7554%、2.4221%，相对官方原版 M0_Ridge 分别下降 0.4398、0.7030、0.4203 pp。12 月工程终检为 1.8139%，只作为接口参照，不参与改选；正式盲测未知。")
    head("5.2　方法边界与后续检验")
    para("当前结论不覆盖冬季。后续应预注册冬季评测、持续跟踪 B2 A 站护栏余量，并保留 C6 作为历史对照；不得使用正式盲测结果回头调参。")
    head("参考文献")
    for i,r in enumerate([
        "Antonanzas J et al. Review of photovoltaic power forecasting. Solar Energy, 2016, 136: 78–111.",
        "Hyndman R J, Athanasopoulos G. Forecasting: Principles and Practice. 3rd ed., 2021.",
        "Koenker R, Bassett G Jr. Regression Quantiles. Econometrica, 1978, 46(1): 33–50.",
        "Shenzhen Loop Area Institute. Mingyue Wanxiang: Renewable Energy Forecasting Agent. GitHub, 2026.",
        "Ke G et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS 30, 2017.",
        "Rabiner L R. A tutorial on hidden Markov models. Proceedings of the IEEE, 1989, 77(2): 257–286.",
    ],1):
        para(f"[{i}] {r}",10.5,align=Align.LEFT,line=1.15)


def summary():
    page("第五章　总结与参考文献")
    head("5.1　三题结论闭环")
    para("Q1/Q2 复现说明纯历史功率模型在固定滚动评测中具有可比基准，场景分层和指标选择会改变模型排序。Q3 先保留 M1_L1 的受控消融记录，再使用 1–11 月物理与随机结构诊断冻结六个候选，最终按五道硬门槛锁定 C6 = 0.5×C2 + 0.5×C5。")
    para("C6 在表 A、B1、B2 和唯一一次公开复核中均低于旧定稿；公开总 nMAE 为 1.7658%。但 C 站公开误差仍高于原版 M0_Ridge，1–11 月未覆盖冬季，公开段不参与改选，正式盲测结果未知。该边界与 Bugfix 前后备份共同构成最终证据链。")
    head("5.2　后续检验")
    para("后续工作应把冬季样本纳入新的预注册评测，并单独分析 C 站的站点偏差；同时保留当前 C6 作为冻结基线，不用正式盲测结果回头调参。")
    head("参考文献")
    for i,r in enumerate([
        "Antonanzas J et al. Review of photovoltaic power forecasting. Solar Energy, 2016, 136: 78–111.",
        "Hyndman R J, Athanasopoulos G. Forecasting: Principles and Practice. 3rd ed., 2021.",
        "Koenker R, Bassett G Jr. Regression Quantiles. Econometrica, 1978, 46(1): 33–50.",
        "Shenzhen Loop Area Institute. Mingyue Wanxiang: Renewable Energy Forecasting Agent. GitHub, commit 065315cc.",
        "Ke G et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS 30, 2017.",
        "Rabiner L R. A tutorial on hidden Markov models. Proceedings of the IEEE, 1989, 77(2): 257–286.",
    ],1):
        para(f"[{i}] {r}",10.5,align=Align.LEFT,line=1.15)

def render():
    import win32com.client
    import pymupdf
    pdf=target.with_suffix(".pdf")
    preview=OUT/"page_previews"
    preview.mkdir(exist_ok=True)
    tmp=ROOT/"_report_render_tmp"
    tmp.mkdir(exist_ok=True)
    copy=tmp/"report.docx"
    shutil.copyfile(target,copy)
    app=win32com.client.DispatchEx("Kwps.Application")
    opened=app.Documents.Open(str(copy),ReadOnly=True)
    try:
        opened.ExportAsFixedFormat(str(tmp/"report.pdf"),17)
    finally:
        opened.Close(False)
    shutil.copyfile(tmp/"report.pdf",pdf)
    with pymupdf.open(pdf) as pages:
        print("Pages:",len(pages))
        assert len(pages)==11, "Check pagination before using this file."
        for i,p in enumerate(pages,1):
            print("Rendered page",i)
            p.get_pixmap(dpi=150).save(str(preview/f"page_{i:02d}.png"))

if __name__=="__main__":
    cover()
    intro()
    pvod()
    study_agy()
    summary_agy()
    doc.core_properties.author="随机过程课程小组"
    doc.core_properties.last_modified_by="随机过程课程小组"
    doc.core_properties.title=target.stem
    doc.save(target)
    if "--docx-only" not in sys.argv:
        render()
