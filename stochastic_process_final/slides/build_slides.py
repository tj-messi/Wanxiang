"""Seven-minute talk with editable notes and three archived pipeline figures."""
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

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
team=json.loads((ROOT/"team.json").read_text(encoding="utf-8-sig"))
deck=Presentation()
W=40/3
deck.slide_width=I(W)
deck.slide_height=I(7.5)
N,O,G,M,WHITE,PALE,LINE="1B365D","C95200","21774D","48637B","FFFFFF","EFF4F8","CFDDE7"
rgb=RGBColor.from_string
times=[15,25,35,35,30,30,25,30,40,40,35,35,25,20,0]
assert sum(times)==420

def style(run,size,color,bold):
    run.font.name="Microsoft YaHei"
    run.font.size=Pt(size)
    run.font.bold=bold
    run.font.color.rgb=rgb(color)
    props=run._r.get_or_add_rPr()
    etree.SubElement(props,qn("a:ea"),typeface="Microsoft YaHei")
    props.set("lang","zh-CN")

def box(x,y,w,h,c,kind=MSO_SHAPE.RECTANGLE):
    shape=s.shapes.add_shape(kind,I(x),I(y),I(w),I(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb=rgb(c)
    shape.line.fill.background()
    shape.shadow.inherit=False
    return shape

def label(x,y,w,h,content,pt=18,c=N,bold=False,align="left"):
    shape=s.shapes.add_textbox(I(x),I(y),I(w),I(h))
    f=shape.text_frame
    f.word_wrap=True
    f.auto_size=MSO_AUTO_SIZE.NONE
    f.margin_top=f.margin_bottom=f.margin_left=f.margin_right=0
    f.vertical_anchor=MSO_ANCHOR.MIDDLE
    for i,line in enumerate(content.splitlines()):
        p=f.add_paragraph() if i else f.paragraphs[0]
        p.alignment={"left":PP_ALIGN.LEFT,"center":PP_ALIGN.CENTER,"right":PP_ALIGN.RIGHT}[align]
        p.space_before=p.space_after=Pt(0)
        p.line_spacing=1.07
        r=p.add_run()
        r.text=line
        style(r,pt,c,bold)
    return f

def middle(x,y,w,h,content,pt=18,c=N,bold=True):
    label(x,y,w,h,content,pt,c,bold,"center")

def pic(name,x,y,w,h):
    path=next((ROOT/"figures").glob(name))
    with Image.open(path) as im:
        ratio=im.width/im.height
    width=min(w,h*ratio)
    s.shapes.add_picture(str(path),I(x+(w-width)/2),I(y+(h-width/ratio)/2),width=I(width))

def start(section,title,source,pt=26):
    global s
    s=deck.slides.add_slide(deck.slide_layouts[6])
    n=len(deck.slides)
    if n==1:
        return
    box(.51,.32,.42,.065,O)
    label(1.04,.17,10,.32,section,13,M,True)
    label(.5,.54,12.4,.65,title,pt,N,True)
    box(.51,1.31,12.29,.016,LINE)
    box(.51,6.96,12.29,.016,LINE)
    label(.53,7.0,11.37,.34,source,11,M)
    label(12,6.98,.8,.38,f"{n:02} / {len(times)}",12,N,True,"right")

def notes(content):
    i=len(deck.slides)-1
    f=s.notes_slide.notes_text_frame
    f.clear()
    r=f.paragraphs[0].add_run()
    r.text=(f"建议 {times[i]} 秒。 " if times[i] else "答辩备用，不计时。 ")+content
    style(r,16,N,False)

def point(y,k,v,c=O,x=8.42,w=4.45):
    box(x,y+.08,.045,1.14,c)
    label(x+.21,y,w-.21,.5,k,20,c,True)
    label(x+.21,y+.53,w-.21,.82,v,16,N)

def band(y,msg,c=N):
    box(.5,y,12.3,.72,c)
    middle(.61,y,12.08,.72,msg,18,WHITE)

def flow(x,y,w,txt,c=N,h=.72):
    box(x,y,w,h,c)
    middle(x+.04,y,w-.08,h,txt,16,WHITE if c!=PALE else N)

def arrow(x,y,w=.32,h=.38):
    box(x,y,w,h,"96AEC1",MSO_SHAPE.CHEVRON)

def pipeline(name,summary):
    pic(f"ppt_diagrams/fig_ppt_{name}_codex.png",.5,1.36,12.3,5.08)
    box(.51,6.49,12.29,.43,PALE)
    middle(.57,6.48,12.17,.43,summary,16)

start("","","")
box(0,0,W,7.5,N)
box(.75,.77,.66,.068,"F79346")
label(1.58,.58,8,.43,"同济大学    /    随机过程期末汇报",17,"D4E6F4",True)
label(.72,1.43,12,.92,"基于随机过程视角的光伏功率预测：",38,WHITE,True)
label(.75,2.45,12,.62,"任务建模、工作流复现与自主算法验证",26,"D8E8F4")
# Cover trace: show the actual 96 observations from the Q1 window.
values=pd.read_csv(ROOT/"q1_q2_pvod/tables/q1/single_window.csv").y.to_numpy()
for i,v in enumerate(values):
    h=.035+1.6*v/values.max()
    box(.76+.124*i,5.12-h,.083,h,"F59251" if v>values.max()*.72 else "74AEC8")
label(.77,5.61,7.8,.48,team["members"],19,WHITE,True)
label(9,5.61,3.61,.48,team["date"],18,WHITE,True,"right")
label(.77,6.27,12,.51,"GitHub 个人账号："+team["github"]+"     /     "+team["fork"],16,"D8E8F4")
notes("大家好，我是朱俊泽。图中是光伏电站一天的功率。拿到明天的天气预报以后，过去七天的观测还能让预测更准吗？\n封面信息（不朗读）："+team["date"]+"，"+team["members"]+"。分工："+team["contribution"])

start("问题背景    /    07:00","预测明天的光伏功率，历史观测能给天气预报补充什么？","时间分配含开场与总结，第 15 页答辩备用。")
for i,(code,title,num,a,b,c) in enumerate([
    ("任务定义    /    01:15","预测时能看到什么？","每天 96 点","每 15 分钟记录一次功率","区分历史、预报和事后实测",N),
    ("Q1 + Q2    /    02:00","复现路线 B，比较误差","32 个测试窗","同一场站比较三种模型","按预报辐照变化分组",G),
    ("Q3    /    03:45","检验历史的增量","8 个模型","比较仅用预报与加入历史","按预注册规则锁定模型",O)]):
    x=.5+i*4.22
    box(x,1.82,3.84,3.75,PALE)
    box(x,1.82,3.84,.08,c)
    label(x+.26,2.08,3.4,.42,code,17,c,True)
    label(x+.26,2.67,3.48,.51,title,22,N,True)
    label(x+.26,3.4,3.4,.72,num,30,c,True)
    label(x+.26,4.39,3.48,.91,a+"\n"+b,16,M)
    if i<2:
        arrow(x+3.9,3.47,.24,.42)
band(5.99,"预测只能使用起点前已知的信息，未来实测留给评分和误差分析。")
notes("电网要提前安排明天的发电计划，但光伏出力随天气变化。我们把每十五分钟记录的功率看作一条随机过程样本路径。前两题先看只知道过去功率能预测多准，再按天气变化比较误差。第三题加入预报，检验七天历史是否还能提高精度。")

start("任务剖析    /    预测时可用的信息","两大任务数据契约清晰分离：纯历史功率外推 vs 历史观测与次日预报融合",
      "PVOD station00：2019-05-13 17:45 起  ·  学生包 A01：2025-12-07  ·  single_window.csv、public_points.csv",24)
pipeline("task_io","15 分钟一点    |    预测日一次输出，不读当日实测    |    训练峰值 5.125781 与装机 8 / 15 / 25 MW 分开归一")
notes("上排是第一、二题。深蓝线是实测，橙色虚线是预测。模型读入最近七天的功率，每次往后推九十六点，气象列只用于事后分组。下排是学生包的 A 站，预测日零点能拿到七天历史和次日气象预报。一次调用就要给出全天曲线，不能边看实测边更新。历史是可选输入，最后入选的模型只用预报。两套数据的归一化分母不同，不能直接比较百分数。")

start("Q1 + Q2    /    明月·万象路线 B","路线 B 以 60/20/20 滚动评测对比三类纯功率模型：持续性、线性与树模型",
      "Wanxiang  ·  packages/energy-expert/examples/pvod_models_pipeline.py  ·  q2/selection.json、ranking.csv",24)
pipeline("q12_pipeline","版本 065315cc    |    过去 672 步预测未来 96 步    |    验证段和测试段内权重冻结，只更新可见历史")
notes("原始序列有重复时间和缺口。我们去重后保留最后一段连续观测，不插值，再按六比二比二划分。中间三种模型分别重放昨日曲线、对滞后特征做线性加权、用树逐轮纠偏。后两种只在训练段内滚动搜索。右侧先按验证误差排名，然后固定配置，用训练和验证数据重新拟合。进入测试段后，历史窗口每天前移，模型权重保持不变。")

start("Q1    /    明月·万象路线 B","AutoRidge 领跑纯功率评测，测试 MAE 比 SeasonalNaive 低 6.0%","PVOD station00  ·  Wanxiang 065315cc  ·  q1/ranking.csv、single_window.csv",24)
pic("fig1_q1_window.png",.37,1.63,7.91,4.83)
point(1.67,"0.350358  对  0.372719","测试 MAE，32 个完整窗\n验证排名同样为第一、第二")
point(3.37,"每次预测 96 点","每 15 分钟一点，步长 96\n验证和测试段内冻结权重",G)
point(5.07,"气象不进入模型","预测时只读已知功率\n图示窗口按种子 42 抽取",N)
notes("左图是固定种子抽出的一个测试窗。绿线重放昨日曲线，橙线是岭回归。后半段两条预测都高于实测。汇总三十二窗，岭回归在验证和测试都排第一，平均绝对误差从零点三七三降到零点三五零。百分之六是相对降幅。接下来把这些窗口按天气变化拆开看。")

start("Q2    /    本样本的分组结果","平均 MAE 随场景反转，小变化组 RMSE 仍由 AutoRidge 领先","训练段相邻预报辐照和绝对差中位数 709.28  ·  q2/change.csv、paired.csv、power_check.csv",25)
pic("fig2*_a_codex.png",.42,1.41,7.65,5.39)
point(1.58,"小变化 5/8，大变化 15/24","前者为朴素法胜窗，后者为岭回归\n删任一窗不改组内平均 MAE 方向",G,8.02,4.88)
point(3.33,"小变化全天 RMSE","AutoRidge  0.299542\nSeasonalNaive  0.311156",O,8.02,4.88)
point(5.03,"AutoLGBM 仅限本配置","原始 MAE  0.902125\n负值置零后  0.841281（事后）",N,8.02,4.88)
notes("按相邻两窗预报辐照总和的绝对差分组，阈值取训练段中位数。看平均绝对误差，小变化组朴素法胜五窗，大变化组岭回归胜十五窗。逐一删窗方向不变，但换成均方根误差，小变化组还是岭回归更低。树模型只代表本次配置，负值置零仅作事后复算，主表保留原值。")

start("Q2    /    最大误差窗","6 月 7 日起的辐照骤增窗中，纯功率预测没跟上出力上升","2019-06-07 17:45 起  ·  验证冠军 AutoRidge 的最大测试 MAE 窗，并列取最早起点  ·  q2/worst_window.csv、opposite.csv")
pic("fig2*_b_codex.png",.33,1.46,7.65,5.23)
point(1.56,"实测辐照和增加 12,843","相对紧前 96 点\n预报辐照和也增加 14,394.16",G,8.05,4.76)
point(3.24,"平均功率 0.898 → 1.421","AutoRidge 仅预测 0.695\n该窗 MAE 为 0.725949",O,8.05,4.76)
point(4.98,"引入次日预报后呢？","32 窗中有 3 窗变化方向相反\n个例引出问题，不能确定成因",N,8.05,4.76)
notes("这是验证冠军岭回归在测试中误差最大的一窗。与前一天相比，预报和实测辐照都上升，平均功率升到一点四二，岭回归却只给出零点七零。还有三窗的预报和实测变化方向相反。于是我们问，有了预报，历史能不能帮助修正误差？")

start("Q3    /    研究假设与时间线","日辐照有持续性，预报日均误差的一阶相关却接近零","A / B / C 三站，描述统计截至 2025-11-29  ·  一阶相关接近零不等于白噪声  ·  results/schedule.csv")
for x,name,score,c in [(.5,"实测日辐照和","0.699     0.725     0.612",N),(6.82,"辐照预报日均误差","0.023     0.006     0.027",G)]:
    box(x,1.62,5.98,1.58,PALE)
    middle(x,1.72,5.98,.49,name+"     /     A、B、C",16,c)
    middle(x,2.22,5.98,.71,score,27,c)
middle(.5,3.47,12.3,.51,"若七天历史有增量，开发均值和回放误差应同时降低，且至少胜 3/4 折。",18)
for x,w,t,sub,c in [(.5,2.86,"开发 4 × 32 天","04-20 至 08-25",N),(3.74,2.73,"96 天模拟回放","08-26 至 11-29",N),(6.85,1.26,"锁模","定稿",O),(8.5,2.14,"12 月公开","4 日复核",G),(11.03,1.77,"正式盲测","未知",M)]:
    flow(x,4.42,w,t,c,.82)
    middle(x,5.28,w,.53,sub,16,M,False)
    if x<11:
        arrow(x+w+.08,4.67,.23,.31)
band(6.02,"开发期定参数，回放参与选模，公开结果不用于改选。")
notes("三座模拟电站的天气状态不可见。实测日辐照和的一阶相关都超过零点六，但预报日均误差的相关接近零。天气有持续性，不代表误差也容易预测。我们用四折确定参数和无历史基准，再用九十六天回放参与选拔。锁模后才核对十二月的四个预测日。")

start("Q3    /    五级消融与两条特征支路","双支路受控建模管线：能否分离气象特征、L1 目标、滞后历史与 HMM 滤波效应？",
      "M1 改变损失与正则，不能单独归因于损失  ·  candidates.py、results/lock.json、decision.json",24)
pipeline("q3_pipeline","效率比先汇总有效日照段，分母不足记为缺失    |    训练折全局 EM 估参，推理只做七日前向滤波")
notes("蓝线表示预报，绿线表示历史。原版只看预报辐照。第一组加入气温、周期和当日预报形态，用同样的十二维特征比较岭回归和中位数回归，但正则也变了。第二组用树拟合残差，第三组保持树参数不变，只加十维历史特征。效率比先对有效日照段求和，分母太小就记为缺失。最后一组共享发射模型，比较固定先验与七天滤波先验。训练折内用全局估计，预测时只往前读。")

start("Q3    /    八模型同窗对比","预注册规则选出 M1_L1，两个历史方案均未满足全部条件","含夜间，三站等权，单位为 %  ·  蓝灰为其他模型，橙色为定稿，绿色为 M3  ·  results/folds.csv、decision.json",25)
pic("fig3*.png",.5,1.43,12.3,4.42)
for i,(c,txt) in enumerate([(N,"同架构：M3 比 M2\n回放低 0.2851 pp"),(O,"M3 回放和公开最低，但对 M1_L1\n开发高 0.0627 pp，仅胜 2/4 折"),(G,"M1 两版同时改变损失与正则\nL2 / L1 的 α 为 1.0 / 0.0")]):
    x=.51+i*4.13
    box(x,5.94,4.02,.04,c)
    middle(x,6,4.02,.86,txt,16,c)
notes("先看同架构消融。绿色的 M3 比只用预报的 M2 多了七天历史，回放降低零点二八五一个百分点。再看跨模型选拔，比较对象变成了橙色的中位数回归，它是无历史模型中开发均值最低的。虽然 M3 在回放和公开都最低，但相对橙色模型，开发均值高零点零六二七个百分点，只赢两折，没达到三折。不能用锁模后的公开表现回头改选。")

start("Q3    /    状态滤波诊断","滤波改变了状态后验，但只通过了两项对照中的一项","差值 = 滤波版减对照，负值为改善  ·  TV 为后验概率差绝对值之和的一半  ·  results/paired_days.csv、decision.json")
flow(.55,1.72,5.87,"训练折全局 EM   /   4 状态，每状态 2 个高斯分量")
middle(.55,2.46,5.87,.56,"转移矩阵对角均值 0.64 至 0.76",16,M)
flow(.55,3.13,2.64,"静态：训练占比",PALE)
flow(3.39,3.13,3.03,"动态：七日前向滤波",G)
for x in [1.65,4.7]:
    box(x,3.98,.37,.34,"91A9BB",MSO_SHAPE.DOWN_ARROW)
flow(.55,4.46,5.87,"同一发射分布与当日预报似然，各自训练预测头")
middle(.55,5.42,5.87,.64,"后验 TV 均值  0.24 至 0.29",21,G)
middle(.55,6.09,5.87,.48,"后验改变不能证明恢复了真实天气状态。",16,M,False)
for i,(title,a,b,d,c) in enumerate([
    ("对静态先验：通过","开发 −0.0742 pp，胜 3/4 折","回放 −0.000146 pp","胜 6/12 日，日差中位数 +0.0987 pp",G),
    ("对 M1_L1：未通过","开发 −0.0297 pp，胜 3/4 折","回放 +0.1163 pp","回放误差高于无历史基准",O)]):
    y=1.69+2.6*i
    box(6.84,y,5.94,2.31,PALE)
    label(7.11,y+.13,5.42,.49,title,20,c,True)
    label(7.11,y+.71,5.42,.43,a,16)
    label(7.11,y+1.14,5.42,.46,b,19,c,True)
    label(7.11,y+1.69,5.42,.4,d,16)
notes("滤波有没有改变预测依据？两版用同一天的预报更新，起始先验不同。后验总变差距离在零点二四到零点二九之间，说明滤波改变了状态分布，不证明恢复了真实天气。对静态版，回放均值只低了约万分之一个百分点，十二天各胜一半，日差中位数还为正。对无历史基准，回放高了零点一一六三个百分点，所以滤波版没有入选。")

start("Q3    /    敏感性与公开复核","C 站公开段以高估为主，B 站高误差日仍优于原版","M1_L1 相对 M0_Ridge；正偏差表示高估  ·  results/worst_replay.csv、public_points.csv、paired_days.csv")
pic("fig4_q3_diagnostics_and_case.png",.4,1.38,12.5,4.13)
for x,w,c,lines in [
    (.51,3.58,N,"B 站 10-04 高误差日\n8.7777% 对 9.5996%\nM3 开发仅胜两折，不回选"),
    (4.26,3.76,G,"开发、回放、公开等权胜日\n8/16、9/12、1/4\n留一折仅 1/4 次居无历史首位"),
    (8.19,4.62,O,"C 站 3/4 日变差，站差 +0.7054 pp\n贡献 +0.2351 pp，正辐照 156 点未触边\n偏差 −2.0292% → +2.1474%")]:
    box(x,5.58,w,.04,c)
    middle(x,5.66,w,1.23,lines,16,c)
notes("定稿相对原版，在开发、回放和公开分别赢了八天、九天和一天。每次去掉一个开发折，四次中只有一次保住无历史第一。左图是十月四日 B 站，预报辐照偏低，定稿误差虽大，仍好于原版。右图的 C 站在公开段以高估为主，四天中三天变差，给总分增加约零点二三五个百分点。预报辐照为正的点都没有触及裁剪边界。")

start("Q3    /    接口与复现","原版 run.py 在 CPU 上用时 11.87 秒，定稿与冻结预测逐点吻合",
      "计时：driver_seconds.log  ·  一致性：results/verification.json  ·  样本调用顺序可逆，单日 96 行保持时间升序",24)
flow(.52,1.57,3.11,"fit(train)",N,.72)
arrow(3.76,1.76,.3,.34)
flow(4.18,1.57,5.14,"predict(models, history, forecast)",G,.72)
arrow(9.44,1.76,.3,.34)
flow(9.86,1.57,2.94,"(96,)  有限值，MW",N,.72)
middle(.52,2.33,3.11,.53,"只拟合传入的训练集",16,M,False)
middle(4.18,2.33,5.14,.53,"定稿只读次日预报，不更新模型",16,M,False)
middle(9.86,2.33,2.94,.53,"一次返回全天曲线",16,M,False)
box(.52,3.08,5.78,3.55,PALE)
label(.78,3.23,5.25,.5,"离线核验",20,N,True)
for i,(key,value) in enumerate([("原版 run.py","哈希与学生包一致"),
                               ("冻结预测对齐","96 例，共 9,216 点"),
                               ("最大绝对差","3.553 × 10"),
                               ("逆序调用样本","各样本结果一致")]):
    y=3.89+i*.63
    label(.78,y,2.3,.5,key,16,M)
    field=label(3,y,3.05,.5,value,16,G,True,"right")
    if key=="最大绝对差":
        # Native superscript avoids WPS falling back for the Unicode superscript minus.
        exp=field.paragraphs[0].add_run()
        exp.text="−15"
        style(exp,16,G,True)
        exp._r.get_or_add_rPr().set("baseline","30000")
        unit=field.paragraphs[0].add_run()
        unit.text=" MW"
        style(unit,16,G,True)
label(6.66,3.18,6.1,.54,team["github"]+"/Wanxiang",21,N,True)
label(6.66,3.82,6.1,.48,"stochastic_process_final/",17,O,True)
for i,(path,detail) in enumerate([("q1_q2_pvod/","复现、分组与误差表"),
                                ("q3_experiments/","消融与验证记录"),
                                ("Wanxiang_PV_Student/","定稿与原驱动")]):
    y=4.45+i*.55
    box(6.67,y+.15,.09,.09,G)
    label(6.88,y,3.2,.43,path,16,N,True)
    label(10.04,y,2.82,.43,detail,16,M,False,"right")
label(6.65,6.1,6.18,.55,"从课程包补入 train.csv，再运行 python run.py",16,N)
notes("原版驱动没有改动。定稿按站拟合，预测时一次返回九十六个有限值。把九十六个样本倒过来调用，结果不变。与冻结预测逐点比较，最大差异只在浮点精度量级。右侧三个目录分别保存复现、消融和定稿，补入课程训练表就能运行。")

start("总结    /    后续检验","保留 M1_L1：公开 nMAE 为 1.9801%，高于原版 1.8383%","公开复核不参与改选，正式盲测结果未知。下列两项是后续实验计划。",25)
for i,(a,b,d,c) in enumerate([("Q1","总体 MAE 低 6.0%","AutoRidge 对比昨日同刻基准",N),("Q2","小变化组两指标分歧","MAE 选朴素法，RMSE 选岭回归",G),("Q3","公开段净增 0.1417 pp","按预注册规则定稿，不回选 M3",O)]):
    y=1.64+i*1.08
    flow(.53,y,1.25,a,c,.88)
    box(1.78,y,11,.88,PALE)
    label(2.1,y,5,.88,b,21,c,True)
    label(7.1,y,5.65,.88,d,17)
for x,c,title,detail in [(.53,N,"后续 1   分离损失与正则的影响","固定特征与正则设置，再比较两种损失。"),
                         (6.84,G,"后续 2   检验偏差是否持续","增加跨季节滚动窗口，逐站跟踪有符号偏差。")]:
    box(x,5.18,5.95,.045,c)
    label(x+.08,5.39,5.84,.5,title,19,c,True)
    label(x+.08,6.03,5.84,.5,detail,16,N)
notes("岭回归总体领先，但场景和指标会改变排名。加入预报后，历史增益不够稳定。定稿公开误差高于原版，盲测仍未知。后续要分开检验损失和正则，再跨季节跟踪偏差。谢谢大家。")

start("备用    /    答辩速查","四个问题：如何理解选模、对照和盲测结果？","证据：q2/power_check.csv、results/folds.csv、decision.json、verification.json、figures/diagnostics.json")
for i,(a,b) in enumerate([
    ("为什么不回选 M3？","回放 2.8525%、公开 1.7559% 均最低；但对 M1_L1\n开发高 0.0627 pp，且只胜 2/4 折，未达到三折。"),
    ("能归因于损失函数吗？","不能。M1 共用 12 维特征，但岭回归 α = 1.0，\n中位数回归 α = 0.0；损失与正则同时变化。"),
    ("负值置零会怎样？","AutoLGBM 原始 MAE 0.902125，事后置零为 0.841281。\n保留原值，三次搜索和输出约束均未单独检验。"),
    ("公开段等于盲测吗？","回放参与选拔，公开仅有 4 个预测日，不改变定稿。\n正式盲测在训练期之后，每站 12 例，结果未知。")]):
    y=1.61+i*1.29
    box(.51,y,12.29,1.14,PALE if i%2==0 else WHITE)
    label(.7,y,.75,1.14,f"0{i+1}",21,O,True)
    label(1.44,y,3.85,1.14,a,18,N,True)
    label(5.24,y,7.5,1.14,b,16)
notes("先说明开发、回放、公开三段的角色。若问显著性，指出胜日和逐窗删除是描述性敏感性检查，不能推出统计显著。若问数据泄漏，定稿只读传入预报，训练仅依赖传入训练集，模型不会跨样本更新。")
def v3_overrides():
    """Update the late Q3 slides while preserving the existing drawing layout."""
    def set_box(slide_no, shape_no, value):
        shape = deck.slides[slide_no-1].shapes[shape_no]
        if not hasattr(shape, "text_frame"):
            return
        runs = [r for p in shape.text_frame.paragraphs for r in p.runs]
        if runs:
            runs[0].text = value
            for run in runs[1:]:
                run.text = ""

    def replace(slide_no, mapping):
        for shape in deck.slides[slide_no-1].shapes:
            if not hasattr(shape, "text_frame"):
                continue
            for p in shape.text_frame.paragraphs:
                for run in p.runs:
                    for old, new in mapping.items():
                        run.text = run.text.replace(old, new)

    def set_note(slide_no, value):
        frame = deck.slides[slide_no-1].notes_slide.notes_text_frame
        runs = [r for p in frame.paragraphs for r in p.runs]
        if runs:
            runs[0].text = value

    set_box(2, 2, "预测明天的光伏功率：历史观测能给天气预报补充什么？")
    set_box(9, 2, "双支路受控管线：M0–M4 → Step 1 诊断 → v3 C6 等权融合")
    set_box(9, 4, "修复已过审契约后的首次有效实现  ·  q3_boost/v3_summary.json")
    set_box(10, 2, "v3 六候选冻结：五道硬门槛后唯一锁定 C6")
    set_box(10, 4, "C1–C6 为预注册候选；D1–D6 仅作诊断  ·  q3_boost/v3_decision.json")
    set_box(12, 2, "敏感性与公开复核：C6 总 nMAE 1.7658%，正式盲测仍未知")
    set_box(13, 2, "接口与复现：run.py 输出 2.4727% / 1.7658%，C6 通过工程验收")
    set_box(13, 4, "单线程 18.31 s；默认 21.21 s（独立复测 23.32 s）  ·  逆序差 0.0 MW")
    set_box(14, 2, "冻结 C6：公开总 nMAE 1.7658%，冬季与正式盲测仍待检验")
    set_box(14, 4, "公开结果不参与改选；C 站 2.1148% 仍高于原版 1.6672%")
    set_box(15, 2, "答辩速查：C6、Bugfix、公开复核与盲测边界")
    set_box(15, 4, "证据：q3_boost/v3_*、Stage 2 结果、results/folds.csv、verification.json")
    set_box(15, 10, "M3 仍保留为 v2 对照；其开发仅胜 2/4 折。\nC6 候选池和五道门槛在公开复核前已冻结。")
    set_box(15, 14, "不能。M1 同时改变损失和正则；Bugfix 只修复夜间置零与 delta 契约，\n未改变候选池、门槛或 12 月边界。")
    set_box(15, 18, "C6 的夜间置零是接口硬约束。AutoLGBM 的负值置零仍只作事后复算，\n不能据此改选候选。")
    set_box(15, 22, "不是。公开段只有 4 日 12 例，不参与改选；\n正式盲测在训练期之后，结果未知。")
    set_box(12, 9, "B 站 10-04 高误差日\nC6 按冻结规则输出\nB1/B2 不重训对齐")
    set_box(12, 11, "公开总 nMAE 1.7658%\nA 1.7239% · B 1.4587%\nC 2.1148%")
    set_box(12, 13, "C 站高于原版 1.6672%\n但较 M1_L1 降 −0.2578 pp\n正式盲测结果未知")

    replace(9, {"M1_L1": "C6", "八模型": "六候选", "0.2851 pp": "0.3188 pp",
                "0.0627 pp": "0.0127 pp"})
    replace(10, {"M1_L1": "C6", "0.0297 pp": "0.0938 pp", "0.1163 pp": "0.1323 pp"})
    replace(12, {"M1_L1": "C6", "1.9801%": "1.7658%", "2.3726%": "2.1148%",
                 "1.6672%": "1.6672%", "0.2351 pp": "0.2143 pp"})
    replace(13, {"11.87": "18.31", "3.553": "1.599", "1.8383%": "1.8383%",
                 "1.9801%": "1.7658%"})
    replace(14, {"M1_L1": "C6", "1.9801%": "1.7658%", "0.1417 pp": "0.2143 pp",
                 "公开段净增": "公开段净降", "后续检验": "后续检验"})
    replace(15, {
        "答辩速查：C6、Bugfix、公开复核复核与盲测边界": "答辩速查：C6、Bugfix、公开复核与盲测边界",
        "证据：q2/power_check.csv、results/folds.csv、decision.json、verification.json、figures/diagnostics.json":
            "证据：q3_boost/v3_*、Stage 2 结果、results/folds.csv、verification.json",
        "回放 2.8525%、公开复核 1.7559% 均最低；但对 C6\n开发高 0.0627 pp，且只胜 2/4 折，未达到三折。":
            "M3 仍保留为 v2 对照；其开发仅胜 2/4 折。C6 的候选池和门槛在公开复核前已冻结。",
        "不能。M1 共用 12 维特征，但岭回归 α = 1.0，\n中位数回归 α = 0.0；损失与正则同时变化。":
            "不能。M1 同时改变损失和正则；Bugfix 只修复夜间置零与 delta 契约，未改变候选池、门槛或 12 月边界。",
        "AutoLGBM 原始 MAE 0.902125，事后置零为 0.841281。\n保留原值，三次搜索和输出约束均未单独检验。":
            "C6 的夜间置零是接口硬约束。AutoLGBM 的负值置零仍只作事后复算，不能据此改选候选。",
        "回放参与选拔，公开复核仅有 4 个预测日，不改变定稿。\n正式盲测在训练期之后，每站 12 例，结果未知。":
            "不是。公开段只有 4 日 12 例，不参与改选；正式盲测在训练期之后，结果未知。",
    })

    set_note(2, "建议 25 秒。前两题复现纯历史功率基线，第三题加入次日预报与七天历史。1–11 月诊断只用于内部筛选，12 月公开复核不参与改选。")
    set_note(9, "建议 40 秒。保留 M0–M4 受控消融，Step 1 只读取 1–11 月并固定物理包络、样条节点和单调门禁。v3 候选池为 C1–C6，C6 固定为 C2 与 C5 的等权组合。")
    set_note(10, "建议 40 秒。表 A 为 2.9134%，七折全胜；B1 为 2.8817%，B2 为 2.4642%。这些数值来自首次有效实现，不能根据公开复核回头改选。")
    set_note(12, "建议 35 秒。12 月只有 4 日 12 例。C6 总 nMAE 1.7658%，A/B/C 为 1.7239%/1.4587%/2.1148%。C 站仍高于原版，但优于旧 M1_L1；正式盲测未知。")
    set_note(13, "建议 25 秒。原版 run.py 未修改。C6 全年默认 21.21 秒、单线程 18.31 秒，独立复测 23.32 秒；36 例形状、边界、夜间置零、输入不变和逆序一致性全部通过。")
    set_note(14, "建议 20 秒。结论是预注册硬门槛内冻结 C6，不是对正式盲测的保证。冬季未覆盖，公开结果不参与改选，后续优先做冬季预注册评测。")
    set_note(15, "答辩备用，不计时。Bugfix 前后 JSON 备份可追溯；C6 不因 12 月结果改选。C 站公开仍高于原版，正式盲测结果未知。")

v3_overrides()
deck.core_properties.author="随机过程课程小组"
deck.core_properties.title="基于随机过程视角的光伏功率预测：任务建模、工作流复现与自主算法验证"
assert len(deck.slides)==len(times)==15
deck.save(OUT/"随机过程期末汇报.pptx")
