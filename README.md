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

2. **第二题：多方法对比与误差分析**  
   沿用第一题的 32 个冻结测试窗，新增 `AutoLGBM` 构成 3 种预测方法对比，用训练集相邻两日预报光照总和绝对差中位数 `709.28` 分为小变化组（8 窗）和大变化组（24 窗），预报信息仅用于事后分组。小变化组按 MAE 是 `SeasonalNaive` 更低（`0.1359` vs `0.1481`），但 RMSE 仍由 `AutoRidge` 领先（`0.2995`）；大变化组 `AutoRidge` 两项指标均领先（MAE `0.4178`、RMSE `0.7863`）；`AutoLGBM` 默认配置未做非负截断，整体测试 MAE 为 `0.902125`（置零参考 `0.841281`）。`2019-06-07` 的突变日说明只看历史功率很难应对骤晴/骤阴。

3. **第三题：引入次日预报的自主建模**  
   在模拟三站数据（`8 / 15 / 25 MW`）上只用 1–11 月（333 天）完成分析与验证，12 月数据留作定型后的单独测试。方法由三部分组成：**三参数物理转换函数 + 折内 z-score 标准化三态共享一阶隐马尔可夫模型（7 步前向滤波） + 单参数平滑**。
   - **7 折扩窗主验证（175 天）**：误差 **`2.7651%`**，7 折均优于岭回归基线（`3.2488%`，降低 `0.4837` 个百分点，相对降低 **`14.9%`**）；89 天长窗回测 **`2.3970%`**。
   - **运行耗时**：全年 365 天拟合加 36 次预测约 **`10.90 s`**（单线程 **`11.07 s`**），仅依赖常规科学计算库。
   - **12 月单独测试**：仅包含 4 天 12 个样本，误差 **`1.9778%`**（较 `SeasonalNaive` `2.4727%` 降低 `20.0%`），因样本较少不作为正式冬季盲测结论。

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
