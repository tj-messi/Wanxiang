# 《随机过程》课程期末小组作业

**基于随机过程建模的光伏功率预测与分析**

- **日期**：2026-12-23
- **GitHub 账号**：[tj-messi](https://github.com/tj-messi)
- **仓库地址**：[tj-messi/Wanxiang](https://github.com/tj-messi/Wanxiang)（Fork 自 [SLAI-wanxiang-automl/Wanxiang](https://github.com/SLAI-wanxiang-automl/Wanxiang)）

## 小组成员与分工

| 姓名 | 学号 | 分工 |
|---|---|---|
| 朱俊泽 | 2351114 | 第一题工作流复现、第二题多方法对比与误差分析、第三题建模与实现、实验报告与汇报主笔 |
| 项文涛 | 2251928 | 部分实验结果与展示可视化 |
| 程嘉豪 | 2553573 | 部分代码复核、实验结果与文档 Review |

## 主要文件

- **实验报告**：[随机过程期末作业报告.pdf](stochastic_process_final/report/随机过程期末作业报告.pdf) · [DOCX 源文件](stochastic_process_final/report/随机过程期末作业报告.docx)
- **汇报 PPT（17 页）**：[随机过程期末汇报.pptx](stochastic_process_final/slides/随机过程期末汇报.pptx)
- **汇报讲稿**：[口语化讲稿](stochastic_process_final/slides/speech_8min_oral.md) · [术语解释讲稿](stochastic_process_final/slides/speech_8min_glossary_guide.md)
- **第三题代码**：[solution.py](stochastic_process_final/Wanxiang_PV_Student/solution.py)
- **详细复现说明**：[stochastic_process_final/README.md](stochastic_process_final/README.md)

## 三题内容与结果概要

> 第一、二题相对误差按训练集峰值（`5.125781`）归一化；第三题按各站装机容量（`8 / 15 / 25 MW`）归一化，两类百分比不直接混比。

1. **第一题：基线模型复现与滚动预测（Agentic Workflow）**  
   使用 PVOD `station00.csv`（去缺口后 `15,802` 个连续点，15 分钟间隔，按时间 `6:2:2` 切分，仅使用过去 7 天纯历史功率 `672` 步预测未来 `96` 步，无未来天气预报）。按题目要求复现 `SeasonalNaive` 与 `AutoRidge` 两种基线；`AutoRidge` 在验证和测试集均排第一，测试 MAE 为 **`0.350358`**（比 `SeasonalNaive` 低 **`6.0%`**），RMSE 为 **`0.697265`**。
   - **三阶段评测机制（`train_validation_test()`）**：① **训练集内调参**：仅在训练集 `9,481` 点内用 `91` 个滚动窗（`h=96, step=96`）做 `num_samples=3` 次超参搜索，锁定 `AutoRidge` 为 `lag=96, α=4.562`（`SeasonalNaive` 无超参）；② **验证集误差选型**：冻结超参，在验证集 `32` 窗逐日滚动计算 MAE 排序选出冠军（`AutoRidge 0.499290` vs `SeasonalNaive 0.508167`）；③ **测试集冻结评估**：在训练+验证历史上重拟合一次后权重彻底冻结，测试集 `32` 窗仅滑动更新可见历史输入并计算 MAE/RMSE。数值计算与排名全部由确定性代码完成，LLM 仅负责流程编排与报告总结。
   - **版本、环境与命令**：项目提交 `065315cc`，Python 3.10，`seed=42`，`context=672`，训练峰值分母 `5.125781`：
     ```bash
     cd packages/energy-expert
     uv run python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv --models SeasonalNaive AutoRidge --h 96 --step 96 --season-length 96 --num-samples 3 --top-k 2 --plot
     ```

2. **第二题：多方法对比与误差分析（3 方法 × 2 场景）**  
   沿用第一题的 32 个冻结测试窗，新增 `AutoLGBM` 构成 3 种预测方法；以训练集相邻两日预报光照总和绝对差中位数 `709.28` 分为小变化组（8 窗）和大变化组（24 窗），同一场景内统一数据划分、预测窗口与 MAE/RMSE 指标（预报仅用于事后分组）。
   - **分组结果**：小变化组按 MAE 是 `SeasonalNaive` 更低（`0.1359` vs `0.1481`），RMSE 仍 `AutoRidge` 领先（`0.2995`）；大变化组 `AutoRidge` 两项指标均领先（MAE `0.4178`、RMSE `0.7863`）；`AutoLGBM` 默认未截断负值，总测试 MAE `0.902125`（置零参考 `0.841281`）。
   - **大误差成因与适用条件**：`2019-06-07` 光照骤增逾万，纯历史 `AutoRidge` 仅预测 `0.695`（实测 `1.421`），低估逾半。适用条件：`SeasonalNaive` 宜极平稳日，`AutoRidge` 宜有波动但可平滑日，默认 `AutoLGBM` 不宜在小搜索预算下直接外推。

3. **第三题：引入次日预报的自主建模与验证**  
   - **研究问题与假设**：已知次日天气预报后，过去 7 天历史观测能否借天气隐状态持续性进一步降低预测误差？**假设 H1**：天气一阶持续性使三态 HMM 优于仅预报模型；**假设 H2**：离散三态优于连续高斯模型（卡尔曼滤波）及 4/5 态。
   - **文献借鉴与独立工作**：借鉴 Rabiner (1989) HMM 前向滤波/EM、Antonanzas et al. (2016) 光伏物理映射、Koenker & Bassett (1978) L1 中位数回归；本组独立完成 1–11 月数据分析、折内 z-score 标准化共享 EM、混合后验中位数与单参数平滑推导及全部实现。
   - **验证、消融/退化案例与结论**：在 1–11 月（333 天）按时间做 7 折扩窗验证（175 天），误差 **`2.7651%`**（7/7 折胜岭回归基线 `3.2488%`，降 `0.4837 pp` / `14.9%`，胜仅预报树 `2.9977%`），**H1 获支持**；连续卡尔曼与 L1 样条落后 `0.21–0.24 pp`、4/5 态过切变差，**H2 获支持**。退化案例：HMM+树融合在副表略低，但主验证上升 `0.0156 pp`（早期树拖高 25 MW C 站 `+0.0802 pp`）。适用范围：平滑权重存在夏降冬升季节变化（`0.90 → 0.60 → 0.75 → 0.85`）。
   - **接口实现与本地自测**：严格按学生包 `README.md` 实现 `solution.py`（全部盲测样本共用同一套算法），未改动 `run.py`；全年 365 天运行 **`10.90 s`**（单线程 `11.07 s`）；12 月 4 天 12 例自测 **`1.9778%`**（较 `SeasonalNaive` `2.4727%` 降 `20.0%`，主要误差在 `12-07` B/C 站正偏，样本少不代表完整冬季盲测）。

## 目录结构

| 路径 | 说明 |
|---|---|
| `stochastic_process_final/Wanxiang_PV_Student/` | 课程原版入口 `run.py` 与第三题定稿 `solution.py` |
| `stochastic_process_final/q1_q2_pvod/` | 第一、二题复现脚本、分组与误差分析结果 |
| `stochastic_process_final/q3_hmm/` | 第三题实验脚本、统计结果（JSON/CSV）与验证代码 |
| `stochastic_process_final/report/` | 11 页实验报告源码、DOCX 与 PDF |
| `stochastic_process_final/slides/` | 17 页 PPTX、图表、构建脚本及两份讲稿 |
| `stochastic_process_final/figures/` | 报告配图（PNG / PDF） |

## 运行方式

需要 Python 3.10+ 及 `numpy`、`pandas`、`scipy`、`scikit-learn`（纯 CPU）。将课程提供的 `train.csv` 放到 `stochastic_process_final/Wanxiang_PV_Student/` 后运行：

```bash
cd stochastic_process_final/Wanxiang_PV_Student
python run.py
```

预期输出：

```text
SeasonalNaive validation nMAE = 2.4727%
solution validation nMAE = 1.9778%
```
