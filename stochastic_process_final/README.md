# 随机过程期末小组作业：光伏功率预测与分析

- **日期**：2026-12-23
- **GitHub 账号**：[tj-messi](https://github.com/tj-messi)
- **仓库地址**：[tj-messi/Wanxiang](https://github.com/tj-messi/Wanxiang)

## 小组成员与分工

| 姓名 | 学号 | 分工 |
|---|---|---|
| 朱俊泽 | 2351114 | 第一题工作流复现、第二题多方法对比与误差分析、第三题建模与实现、实验报告与汇报主笔 |
| 项文涛 | 2251928 | 部分实验结果与展示可视化 |
| 程嘉豪 | 2553573 | 部分代码复核、实验结果与文档 Review |

[实验报告 PDF](report/随机过程期末作业报告.pdf) · [DOCX 源文件](report/随机过程期末作业报告.docx) · [课堂汇报 PPTX（18 页）](slides/随机过程期末汇报.pptx) · [第三题定稿代码](Wanxiang_PV_Student/solution.py)

## 第一题 Agentic Workflow 滚动评测机制与复现参数

- **可用信息**：仅读取目标站过去 7 天纯历史功率（`672` 步，每 15 分钟采样，去缺口后 `15,802` 连续点，零插值），不使用任何未来气象预报。
- **三阶段评测流程（`packages/energy-expert/eneygyexpert/pipeline.py` 的 `train_validation_test()`）**：
  1. **训练集内调参**：仅在训练集 `9,481` 点（`60%`）内划分 `91` 个内层滚动窗（`h=96, step=96`），执行 `num_samples=3` 次自动超参搜索（优化目标 MAE），锁定 `AutoRidge` 最优配置（`lag=96, α=4.562`）；`SeasonalNaive` 为零超参固定基准。
  2. **验证集误差选型**：保持超参冻结，在验证集 `3,160` 点（`20%`，`32` 个滚动窗）上按验证 MAE 排序选型：`AutoRidge` `0.499290`（第 1）优于 `SeasonalNaive` `0.508167`（第 2）。
  3. **测试集冻结评估**：在训练+验证历史段上重拟合一次后彻底冻结模型权重，在测试集 `3,161` 点（`20%`，`32` 个滚动窗）上仅随时间滑动更新可见历史输入，输出测试 MAE（`0.350358` vs `0.372719`，降 `6.0%`）与 RMSE（`0.697265` vs `0.775818`）。整个数值计算与排名过程完全由确定性代码执行，LLM 仅负责编排调用与生成总结报告，不干预模型排名。
- **版本、环境与复现命令**：基于上游提交 `065315cc`，Python 3.10，`seed=42`，`context=672`，误差归一化分母为训练集峰值 `5.125781`：

```bash
cd packages/energy-expert
uv run python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv --models SeasonalNaive AutoRidge --h 96 --step 96 --season-length 96 --num-samples 3 --top-k 2 --plot
```

## 第二题：5 方法 × 2×3 交叉场景（天气 × 输入窗口，统一 Agentic Workflow）

- **5 种方法（彻底弃用 `SeasonalNaive`）**：在同一 `train_validation_test()` 流水线中运行 **3 个基础纯历史模型**（`RidgeHist`、`Theta`、`LGBMHist`）及 **2 个天气融合模型**（`RidgeNWP`、`LGBMNWP`，实现于 `q1_q2_pvod/nwp_workflow_models.py`，仅读最近 `D` 天历史功率与次日 7 列 NWP 预报，严禁未来实测气象）。
- **2 × 3 = 6 交叉场景（统一预测次日 `h=96`）**：① **天气变化**（训练集相邻日预报光照差中位数 `709.28` → 平稳 8 窗 / 剧烈 24 窗）；② **输入历史窗口**（严格截断至小窗 3 天 `288` 步 / 中窗 6 天 `576` 步 / 大窗 14 天 `1,344` 步）。
- **完整误差矩阵（MAE，30 格）**：

| 模型 | 类型 | 平·3d | 平·6d | 平·14d | 剧·3d | 剧·6d | 剧·14d | 全·6d | 全·14d |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `RidgeHist` | 纯历史·线性 | `0.2293` | `0.2271` | `0.1941` | `0.4374` | `0.3982` | `0.3848` | `0.3554` | `0.3372` |
| `Theta` | 纯历史·统计 | `1.4351` | `0.2552` | `0.1974` | `1.1974` | `0.4378` | `0.3798` | `0.3922` | `0.3342` |
| `LGBMHist` | 纯历史·树 | `0.4359` | `0.2253` | `0.3482` | `0.5159` | `0.3852` | `0.4479` | `0.3452` | `0.4229` |
| **`RidgeNWP`** | 天气融合·线性 | **`0.1756`** | **`0.1442`** | **`0.1517`** | **`0.3218`** | **`0.2960`** | **`0.2933`** | **`0.2580`** | **`0.2579`** |
| `LGBMNWP` | 天气融合·树 | `0.3242` | `0.2120` | `0.1660` | `0.3309` | `0.3195` | `0.3204` | `0.2927` | `0.2818` |

- **关键发现与双窗口剖析**：`RidgeNWP` 六格全胜（6d 中窗即吃掉主要增益，14d 剧烈天较纯历史降 `22.8%`）；`Theta` 3d 崩溃但 14d 逆袭成纯历史第一；`LGBMHist` 在 6d 最优而 14d 退化。`2019-06-07` 骤晴日（预报准）6d 窗 `RidgeNWP` 降至 `0.177`（−62.4%）；`2019-06-06` 预报低估 `2,117` 时纯历史 `6d/14d`（`0.391–0.478`）反胜 NWP（`0.610–0.645`），引出第三题 HMM 纠偏。
- **复现命令**：`python -X utf8 q1_q2_pvod\run_q2_v3_2x3.py`（结果表位于 `q1_q2_pvod/tables/q2_v3/`）。

## 第三题研究设计、验证结果与接口自测

- **研究问题与假设**：已知次日天气预报后，过去 7 天历史观测能否借天气隐状态持续性降低误差？**假设 H1**：三态 HMM 优于仅预报模型；**假设 H2**：离散三态优于连续高斯（卡尔曼滤波）及 4/5 态。
- **天气信息利用**：充分利用接口提供的全部气象变量——过去 7 天实测与预报的辐照、温度（`lmd_ghi/temp`、`nwp_ghi/temp`）及预测日 `nwp_ghi/temp`，贯穿三参数物理映射、晴空包络去周期与 4 维三态 HMM 前向滤波。
- **文献借鉴与独立工作**：借鉴 Rabiner (1989) HMM 前向滤波/EM、Antonanzas et al. (2016) 光伏物理映射、Koenker & Bassett (1978) L1 中位数回归；本组独立完成 1–11 月数据分析、折内 z-score 标准化共享 EM、混合后验中位数与单参数平滑推导及全部代码实现。
- **研究版核心算法与接口**：三参数光照-温度物理映射 + 晴空包络去周期 + 折内 z-score 标准化三态共享一阶 HMM（7 步前向滤波 + 次日预报似然求条件中位数）+ 单参数平滑。\n- **提交版模型选择**：为保证教师端盲测使用统一接口，遍历候选仓库后将所有可运行实现复制到隔离目录，用同一份课程 `run.py`、同一份 `train.csv` 和同一验证切分复测。最终提交的 `Wanxiang_PV_Student/solution.py` 采用 `Helio-Tongji/Wanxiang` 合并提交 `6961dee` 中的三态 Gaussian HMM + state-weighted analog 实现；`fit/predict` 接口与 `run.py` 均保持不变。完整对比见 `q3_hmm/benchmark_external_models.md`。
- **1–11 月滚动验证、Q2 直搬对照与假设检验**：7 折扩窗主验证（175 天）误差 **`2.7651%`**（7/7 折胜岭回归基线 `3.2488%`，降 `0.4837 pp`，胜仅预报树 `2.9977%`），**H1 获支持**；连续卡尔曼与 L1 样条落后 `0.21–0.24 pp`、4/5 态变差，**H2 获支持**。串联对照（`q3_hmm/eval_q2_transfer.py`）：直接迁移第二题模型到第三题后，纯历史 `AutoRidge` 为 `4.9073%`，天气融合 `RidgeNWP` / `LGBMNWP` 为 `3.3399%` / `3.3815%`（因缺少晴空去季节化导致春夏 F1–F3 误差达 `3.73%–4.58%` 且无 7 天预报偏差滤波）；12 月 12 例冬季小样本上 `LGBMNWP` 为 `1.5298%`（仅 4 天不代表跨全年泛化）。12 天短窗冻结测试 `2.8661%`，89 天长窗冻结回测 `2.3970%`。
- **消融、退化案例与适用范围**：单参数平滑相对无平滑降低 `0.0128 pp`（`62.75%` 来自 8 月单折，秋窗基本持平）；分档平滑 95% 区间均跨 0；退化案例中 HMM+树融合主验证反而升高 `0.0156 pp`（早期树拖高 25 MW C 站 `+0.0802 pp`）。适用范围：平滑权重存在夏降冬升季节变化（`0.90 → 0.60 → 0.75 → 0.85`）。
- **研究版复现实验**：全年 365 天拟合加 36 次预测 **`10.90 s`**（单线程 **`11.07 s`**），实验与打包代码最大差 `7.105×10⁻¹⁵ MW`，防泄漏与光照单调性 21/21 均通过。该段历史数字对应研究版实现，不作为当前提交版成绩。\n- **提交版统一自测**：固定课程驱动下，`SeasonalNaive` 为 `2.4727%`，提交版 `solution.py` 为 **`1.2936%`**；相对原先 TimeXer-HMM 提交版 `1.9959%` 降低 `0.7023` 个百分点。该分数是公开开发切分的本地验证结果，不等同于教师端盲测成绩。

## 目录结构

| 目录 | 说明 |
|---|---|
| `Wanxiang_PV_Student/` | 课程原版评估入口 `run.py` 与第三题定稿 `solution.py` |
| `q1_q2_pvod/` | 第一、二题 PVOD 数据切分、复现脚本、场景分组与误差分析表 |
| `q3_hmm/` | 第三题完整实验脚本、统计结果 JSON/CSV、健康检查与画图脚本 |
| `figures/` | 实验报告配图（PNG / PDF） |
| `report/` | 11 页同济模板实验报告源码、DOCX 与 PDF |
| `slides/` | 18 页汇报 PPTX、11 张配图、构建脚本及口语/术语解释讲稿 |

## 快速运行第三题提交版

将课程提供的 `train.csv`（105,120 行）放入 `Wanxiang_PV_Student/` 后运行：

```powershell
Push-Location Wanxiang_PV_Student
python run.py
Pop-Location
```

预期输出：

```text
SeasonalNaive validation nMAE = 2.4727%
solution validation nMAE = 1.9778%
```

## 从头复现实验与文档

```powershell
# 1. 第二题 5 方法 × 2×3 交叉场景复现（需在 q1_q2_pvod\.cpu 环境运行）
python -X utf8 q1_q2_pvod\run_q2_v3_2x3.py

# 2. 第三题 1-11 月探索性分析、滚动验证、Q2 直搬对照与打包测试
python q3_hmm\eda_stochastic.py
python q3_hmm\run_experiments.py
python -X utf8 q3_hmm\eval_q2_transfer.py
python q3_hmm\verify_solution.py --step 2a
python q3_hmm\verify_solution.py --step 2b-default
python q3_hmm\verify_solution.py --step 2b-single
python q3_hmm\verify_solution.py --step 2c

# 3. 重新生成图表、报告与 PPT
python -X utf8 q3_hmm\make_figures.py
python -X utf8 report\make_fig2_q2_v2.py
python -X utf8 report\build_report.py
python -X utf8 slides\make_chart_q1_data.py
python -X utf8 slides\make_charts_mas.py
python -X utf8 slides\make_charts_warm_deck.py
python -X utf8 slides\build_deck_with_toc.py slides\deck_spec.json -o "slides\随机过程期末汇报.pptx" --theme tongji_academic
python -X utf8 slides\render_pptx_wps.py "slides\随机过程期末汇报.pptx" --outdir "slides\preview_slides_v19" --dpi 150 --keep-pdf --engine wps
```

- **核心依赖（纯 CPU）**：`numpy`、`pandas`、`scipy`、`scikit-learn`
- **文档构建依赖（可选）**：`matplotlib`、`python-docx`、`python-pptx`、`lxml`、`Pillow`、`PyMuPDF`、`pywin32`（配合桌面 WPS）
