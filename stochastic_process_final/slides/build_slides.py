"""Seven-minute talk. All labels, decision diagrams and speaker notes are editable."""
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
times=[20,25,40,50,35,50,60,55,55,30,0]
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
    label(12,6.98,.8,.38,f"{n:02} / 11",12,N,True,"right")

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

start("","","")
box(0,0,W,7.5,N)
box(.75,.77,.66,.068,"F79346")
label(1.58,.58,8,.43,"同济大学    /    随机过程期末汇报",17,"D4E6F4",True)
label(.72,1.43,12,.92,"基于随机过程视角的光伏功率预测：",38,WHITE,True)
label(.75,2.45,12,.62,"工作流复现、场景误差与自主建模检验",26,"D8E8F4")
# Cover trace: show the actual 96 observations from the Q1 window.
values=pd.read_csv(ROOT/"q1_q2_pvod/tables/q1/single_window.csv").y.to_numpy()
for i,v in enumerate(values):
    h=.035+1.6*v/values.max()
    box(.76+.124*i,5.12-h,.083,h,"F59251" if v>values.max()*.72 else "74AEC8")
label(.77,5.61,7.8,.48,team["members"],19,WHITE,True)
label(9,5.61,3.61,.48,team["date"],18,WHITE,True,"right")
label(.77,6.27,12,.51,"GitHub 个人账号："+team["github"]+"     /     "+team["fork"],16,"D8E8F4")
notes("汇报日期："+team["date"]+"。"+team["members"]+"。分工："+team["contribution"]+"\n明天的光伏功率会重复今天的曲线吗？封面展示的是一段真实的九十六点功率记录。我们先在同一场站比较只读历史功率的方法，再用三站模拟数据问一个更具体的问题：知道明天的气象预报之后，昨天的观测还有多大用处？")

start("研究路线    /    07:00","先看历史功率能预测多少，再检验历史能给预报补充什么","时间分配含开场与总结，答辩备页不计入 7 分钟。")
for i,(code,title,num,a,b,c) in enumerate([
    ("Q1    /    01:25","复现滚动评测","32 窗","同站、同起点、同指标","只读历史功率",N),
    ("Q2    /    01:25","比较场景误差","8 + 24 窗","按预报辐照变化分组","回看误差最大的一窗",G),
    ("Q3    /    04:10","检验历史增量","8 个模型","给定次日气象预报","先定规则，再看公开分数",O)]):
    x=.5+i*4.22
    box(x,1.82,3.84,3.75,PALE)
    box(x,1.82,3.84,.08,c)
    label(x+.26,2.08,3.4,.42,code,17,c,True)
    label(x+.26,2.67,3.48,.51,title,22,N,True)
    label(x+.26,3.4,3.4,.72,num,30,c,True)
    label(x+.26,4.39,3.48,.91,a+"\n"+b,16,M)
    if i<2:
        arrow(x+3.9,3.47,.24,.42)
band(5.99,"同一预测起点只能使用当时已知的信息。")
notes("三道题共享一条规则，先标出预测时刻，后面的实测只能用来评分。第一题给出纯历史基准。第二题固定三种方法的预测起点，按辐照变化分组。第三题换用允许输入预报的数据，分别看历史特征和状态滤波能否带来稳定改善。")

start("Q1    /    明月·万象路线 B","AutoRidge 领跑纯功率评测，测试 MAE 比 SeasonalNaive 低 6.0%","PVOD station00  ·  Wanxiang 065315cc  ·  q1/ranking.csv、single_window.csv",24)
pic("fig1_q1_window.png",.37,1.63,7.91,4.83)
point(1.67,"0.350358  对  0.372719","测试 MAE，32 个完整窗\n验证排名同样为第一、第二")
point(3.37,"每次预测 96 点","每 15 分钟一点，步长 96\n验证和测试段内冻结权重",G)
point(5.07,"气象不进入模型","预测时只读已知功率\n图示窗口按种子 42 抽取",N)
notes("我们复现的是明月·万象路线 B 的官方脚本。训练段内部滚动九十一个窗口搜索，验证集按平均绝对误差排名，测试前再用当时可见的数据拟合一次。左图绿线直接重复昨天，橙线是岭回归，深蓝是实测。图中后半段两条预测都偏高。汇总三十二个窗口，岭回归从零点三七三降到零点三五零，降幅百分之六。这里的百分之六是相对改善，不是功率归一误差。")

start("Q2    /    本样本的分组结果","平均 MAE 随场景反转，小变化组 RMSE 仍由 AutoRidge 领先","训练段相邻预报辐照和绝对差中位数 709.28  ·  q2/change.csv、paired.csv、power_check.csv",25)
pic("fig2*_a_codex.png",.42,1.41,7.65,5.39)
point(1.58,"小变化 5/8，大变化 15/24","前者为朴素法胜窗，后者为岭回归\n删任一窗不改组内平均 MAE 方向",G,8.02,4.88)
point(3.33,"小变化全天 RMSE","AutoRidge  0.299542\nSeasonalNaive  0.311156",O,8.02,4.88)
point(5.03,"AutoLGBM 仅限本配置","原始 MAE  0.902125\n负值置零后  0.841281（事后）",N,8.02,4.88)
notes("我们在训练段确定变化阈值，按相邻两窗的预报辐照和之差的绝对值，分出八个小变化窗和二十四个大变化窗。小变化时重复昨日曲线平均 MAE 更低，胜五窗；大变化时岭回归更低，胜十五窗。逐一删窗结论不变，但只限本样本的平均 MAE。小变化下，强调较大误差的 RMSE 反而仍由岭回归领先。紫色的 AutoLGBM 为八十棵树、至多两叶、L1 目标。置零是事后复算，不能把结果归因于负值或三次搜索，更不能推及所有树模型。")

start("Q2    /    最大误差窗","6 月 7 日起的辐照骤增窗中，纯功率预测没跟上出力上升","验证冠军 AutoRidge 的最大测试 MAE 窗，平局取最早起点  ·  q2/worst_window.csv、opposite.csv")
pic("fig2*_b_codex.png",.33,1.46,7.65,5.23)
point(1.56,"实测辐照和增加 12,843","相对紧前 96 点\n预报辐照和也增加 14,394.16",G,8.05,4.76)
point(3.24,"平均功率 0.898 → 1.421","AutoRidge 仅预测 0.695\n该窗 MAE 为 0.725949",O,8.05,4.76)
point(4.98,"引入次日预报后呢？","32 窗中有 3 窗变化方向相反\n个例引出问题，不能确定成因",N,8.05,4.76)
notes("取验证冠军岭回归在测试中误差最大的一窗。功率读左轴，辐照读右轴。对照紧前二十四小时，实测和预报辐照一起上升，实测平均功率升到一点四二，岭回归只给出零点七零。不过另外三窗里预报和实测的变化方向相反。这个例子给我们一个研究动机：如果能够提前拿到明天的预报，还需要多少历史信息？")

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
notes("学生包有三座模拟电站，各自的天气状态不可直接观测。日辐照和的一阶相关在零点六以上，而预报减实测的日均误差相关只有零点零几。这不证明误差是白噪声。假设是，七天历史中还有预报没表达的信息。我们先用四个连续三十二天的扩窗折确定基准与参数，再在九十六天回放中检验。每个样本前七天是历史，第八天一次预测九十六点。回放参与选模，也被描述统计覆盖。十二月四个预测日仅做对齐，正式盲测未知。")

start("Q3    /    八模型同窗对比","预注册规则选出 M1_L1，两个历史方案均未满足全部条件","含夜间，三站等权，单位为 %  ·  蓝灰为其他模型，橙色为定稿，绿色为 M3  ·  results/folds.csv、decision.json",25)
pic("fig3*.png",.5,1.43,12.3,4.42)
for i,(c,txt) in enumerate([(N,"同架构：M3 比 M2\n回放低 0.2851 pp"),(O,"跨模型：M3 对 M1_L1\n开发高 0.0627 pp，仅胜 2/4 折"),(G,"M1 两版同时改变损失与正则\nL2 / L1 的 α 为 1.0 / 0.0")]):
    x=.51+i*4.13
    box(x,5.94,4.02,.04,c)
    middle(x,6,4.02,.86,txt,16,c)
notes("读这张图要分两步。第一步，固定架构做消融。M2 是只用预报的非线性模型，M3 加了十维历史，开发均值改善零点零一三三个百分点，却只赢两折，回放改善零点二八五一。第二步，跨模型选拔。橙色 M1_L1 是无历史池开发均值最低者，它用十二维预报特征，逐站拟合条件中位数。M3 在回放和公开分别以百分之二点八五二五和一点七五五九最低，但相对橙色模型，开发均值更高且只胜两折，不能据此改选。M1 两版的损失与正则同时变化，也不能把差异只归给损失。")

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
notes("为了单独看状态转移的作用，两版共用同一个高斯混合隐马尔可夫模型。训练折内用全局 EM 估计参数；到每个样本，从训练状态占比重新开始。一版直接用固定先验，一版只向前读七天历史。再用同一天的预报似然更新，分别训练预测头。后验总变差距离约零点二四到零点二九，说明滤波确实改变了分布，不能说明恢复了真实状态。对静态版，回放只低零点零零零一四六个百分点，十二天各胜一半，中位数还为正。换成无历史基准，回放反而更差，因此未入选。")

start("Q3    /    敏感性与公开复核","C 站公开段以高估为主，B 站高误差日仍优于原版","M1_L1 相对 M0_Ridge；正偏差表示高估  ·  results/worst_replay.csv、public_points.csv、paired_days.csv")
pic("fig4_q3_diagnostics_and_case.png",.4,1.38,12.5,4.13)
for x,w,c,lines in [
    (.51,3.58,N,"B 站 10-04 高误差日\n8.7777% 对 9.5996%\nM3 开发仅胜两折，不回选"),
    (4.26,3.76,G,"开发、回放、公开等权胜日\n8/16、9/12、1/4\n留一折仅 1/4 次居无历史首位"),
    (8.19,4.62,O,"C 站 3/4 日变差，站差 +0.7054 pp\n贡献 +0.2351 pp，正辐照 156 点未触边\n偏差 −2.0292% → +2.1474%")]:
    box(x,5.58,w,.04,c)
    middle(x,5.66,w,1.23,lines,16,c)
notes("定稿对原版岭回归的胜日比例从开发期的一半，到回放四分之三，再到公开四天只胜一天。去掉一个开发折重新排名，也只有一次保住无历史第一。看左图，十月四日 B 站预报辐照低于实测，定稿误差很大，却仍比原版低。右图 C 站则有三天更差，站内差加零点七零五四个百分点，除以三贡献零点二三五一。平均有符号偏差从回放的负值转正，回放逐点值为负百分之二点零二九二四九五四。正辐照点没有触及裁剪边界。我们只能说公开段以高估为主，不能推断季节或正则是成因。")

start("结论    /    复现核对","保留 M1_L1：公开 nMAE 为 1.9801%，高于原版 1.8383%","复现：run_pvod.py → analyze.py  /  experiment.py → verify.py  /  原版 run.py  ·  正式盲测结果未知",25)
for i,(a,b,d,c) in enumerate([("Q1","总体 MAE 低 6.0%","AutoRidge 对比昨日同刻基准",N),("Q2","小变化组两指标分歧","MAE 选朴素法，RMSE 选岭回归",G),("Q3","公开段净增 0.1417 pp","按预注册规则定稿，不回选 M3",O)]):
    y=1.64+i*1.08
    flow(.53,y,1.25,a,c,.88)
    box(1.78,y,11,.88,PALE)
    label(2.1,y,5,.88,b,21,c,True)
    label(7.1,y,5.65,.88,d,17)
band(5.13,"PVOD 归一分母：训练峰值 5.125781     |     三站归一分母：装机 8 / 15 / 25 MW")
middle(.5,6.04,12.3,.61,"原驱动未改    /    只读当日预报    /    96 例共 9,216 点对齐    /    逆序调用样本一致",16,M)
notes("最后总结，历史功率在不同场景和指标下表现不同。加入预报后，历史信息也没有稳定通过预设条件。公开段定稿比原版高零点一四一七个百分点，仍按规则保留。两套数据归一分母不同，不能跨题比大小。程序不读目标日实测，原驱动完成校验，正式盲测还没有结果。谢谢大家。")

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
deck.core_properties.author="随机过程课程小组"
deck.core_properties.title="基于随机过程视角的光伏功率预测：工作流复现、场景误差与自主建模检验"
deck.save(OUT/"随机过程期末汇报.pptx")
