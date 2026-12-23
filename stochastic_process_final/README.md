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

[实验报告 PDF](report/随机过程期末作业报告.pdf) · [DOCX 源文件](report/随机过程期末作业报告.docx) · [课堂汇报 PPTX（17 页）](slides/随机过程期末汇报.pptx) · [第三题定稿代码](Wanxiang_PV_Student/solution.py)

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

## 第三题方法与主要结果

第三题采用**纯概率与物理结合**的预测方案：三参数光照-温度到功率物理映射 + 晴空包络去周期 + 折内 z-score 标准化三态共享一阶隐马尔可夫模型（EM 训练，7 步前向滤波与次日预报似然求条件中位数）+ 单参数曲线平滑。

- **1–11 月滚动验证（333 天）**：7 折扩窗主验证（175 天）误差 **`2.7651%`**（7 折均优于岭回归基线 `3.2488%`，降低 `0.4837` 个百分点）；12 天短窗冻结测试 `2.8661%`，89 天长窗冻结回测 `2.3970%`。
- **消融与季节变化观察**：单参数平滑相对无平滑在 175 天主验证上降低 `0.0128` 个百分点，但 `62.75%` 的收益集中在 8 月单折，秋季长窗基本持平；三组对比分档平滑的 95% 置信区间均跨过 0，说明分档权重相比单参数没有明显优势；平滑权重存在夏降冬升的季节变化（`0.90 → 0.60 → 0.75 → 0.85`）。
- **运行耗时与检查**：全年 365 天拟合加 36 次预测默认耗时 **`10.90 s`**（单线程 **`11.07 s`**）；实验代码与打包代码在 792 例上的最大差值为 `7.105×10⁻¹⁵ MW`；防未来信息泄漏测试与光照单调性检查均通过。
- **12 月单独测试**：未改动 `run.py`，4 天 12 个样本上 `SeasonalNaive validation nMAE = 2.4727%`，`solution validation nMAE = 1.9778%`（仅作跑通测试，因样本较少不代表正式冬季盲测表现）。

## 目录结构

| 目录 | 说明 |
|---|---|
| `Wanxiang_PV_Student/` | 课程原版评估入口 `run.py` 与第三题定稿 `solution.py` |
| `q1_q2_pvod/` | 第一、二题 PVOD 数据切分、复现脚本、场景分组与误差分析表 |
| `q3_hmm/` | 第三题完整实验脚本、统计结果 JSON/CSV、健康检查与画图脚本 |
| `figures/` | 实验报告配图（PNG / PDF） |
| `report/` | 11 页同济模板实验报告源码、DOCX 与 PDF |
| `slides/` | 17 页汇报 PPTX、10 张配图、构建脚本及口语/术语解释讲稿 |

## 快速运行第三题定稿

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
# 1. 第三题 1-11 月探索性分析、滚动验证与打包测试
python q3_hmm\eda_stochastic.py
python q3_hmm\run_experiments.py
python q3_hmm\verify_solution.py --step 2a
python q3_hmm\verify_solution.py --step 2b-default
python q3_hmm\verify_solution.py --step 2b-single
python q3_hmm\verify_solution.py --step 2c

# 2. 重新生成图表、报告与 PPT
python -X utf8 q3_hmm\make_figures.py
python -X utf8 report\build_report.py
python -X utf8 slides\make_charts_universal.py
python -X utf8 slides\build_deck_with_toc.py slides\deck_spec.json -o "slides\随机过程期末汇报.pptx" --theme tongji_academic
python -X utf8 slides\render_pptx_wps.py "slides\随机过程期末汇报.pptx" --outdir "slides\preview_slides_v2" --dpi 150 --keep-pdf --engine wps
```

- **核心依赖（纯 CPU）**：`numpy`、`pandas`、`scipy`、`scikit-learn`
- **文档构建依赖（可选）**：`matplotlib`、`python-docx`、`python-pptx`、`lxml`、`Pillow`、`PyMuPDF`、`pywin32`（配合桌面 WPS）
