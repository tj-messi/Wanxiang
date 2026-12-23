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
- **汇报 PPT（18 页）**：[随机过程期末汇报.pptx](stochastic_process_final/slides/随机过程期末汇报.pptx)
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

2. **第二题：五方法 × 2×3 交叉场景对比与误差分析（接入同一 Agentic Workflow）**  
   彻底弃用 `SeasonalNaive`，在同一个 `train_validation_test()` 流水线内接入 **3 个基础纯历史模型**（`RidgeHist`、`Theta`、`LGBMHist`）及 **2 个严格因果天气融合模型**（`RidgeNWP`、`LGBMNWP`，仅读最近 D 天历史功率与次日 7 列 NWP 预报，不读未来实测气象）。统一 `60/20/20` 切分与次日 `h=96` 预测，将 **天气变化**（平稳 8 窗 / 剧烈 24 窗，训练集日差中位数 `709.28`）与 **输入历史窗口**（小窗 3 天 `288` 步 / 中窗 6 天 `576` 步 / 大窗 14 天 `1,344` 步）交叉为 **6 个场景（共 30 格）**：
   - **完整误差矩阵（MAE）**：`RidgeNWP` 六格全胜——平稳 `0.1756 / 0.1442 / 0.1517`，剧烈 `0.3218 / 0.2960 / 0.2933`（6 天中窗已吃掉主要增益，14 天剧烈天较纯历史最优降 **`22.8%`**）；`LGBMNWP` 紧随（平稳 `0.3242 / 0.2120 / 0.1660`，剧烈 `0.3309 / 0.3195 / 0.3204`）。纯历史中，`Theta` 呈现“短窗崩溃（`1.4351 / 1.1974`）→ 14 天逆袭成纯历史第一（全测 `0.3342`）”；`LGBMHist` 呈 U 型过拟合拐点（6d 最优 `0.2253 / 0.3852`，14d 退化至 `0.3482 / 0.4479`）；`RidgeHist` 小窗最稳（全测 `0.3854`）。
   - **双典型大误差剖析与适用条件**：`2019-06-07` 骤晴日（预报准确），6d 中窗下 `RidgeNWP` 较纯历史 `0.470` 直降 **`62.4%`** 至 `0.177`；而 `2019-06-06` NWP 预报低估辐照 `2,117` 时，纯历史 `6d/14d`（`0.391–0.478`）反而胜过 `NWP`（`0.610–0.645`），直接引出第三题三态 HMM 历史状态纠偏。
   - **复现脚本**：`q1_q2_pvod/nwp_workflow_models.py` + `q1_q2_pvod/run_q2_v3_2x3.py`（结果表位于 `q1_q2_pvod/tables/q2_v3/`）。

3. **第三题：TimeXer-HMM 跨模态联合预测自主研究**  
   - **研究问题与假设**：已知次日气象预报和前 7 天观测时，参数未知的隐马尔可夫模型（HMM）能否进行**跨模态联合预测**？**假设 H1**：端到端跨模态联合预测优于“先预测天气标量、再代入物理公式”的两阶段条件预测（`2.7651%`）与官方基线（`3.2488%`）；**假设 H2**：隐状态条件门控交互为核心有效机制，优于无门控拼接及粗暴将原始功率塞入 HMM 发射。
   - **模型设计与文献借鉴**：主借鉴 **Wang et al. (2024), *TimeXer*（NeurIPS 2024）** 的“全局内生令牌 × 外生多尺度片元交互”范式，辅助借鉴 **Perez et al. (2018), *FiLM*（AAAI 2018）** 条件门控、Rabiner (1989) HMM 及 Koenker & Bassett (1978) L1 中位数回归。本组独立完成解析化迁移：左侧三态共享 HMM 输出全局隐状态令牌 `(w_d, k_med, skew, H)`，右侧构造 10 维季节不变外生片元（`MA5/13/25`、云团波动、晨午昏几何基、不确定性项），经 40 维分层 FiLM 门控在功率空间用 Charbonnier 光滑 L1（`eps=2e-4, L2=1e-3`）+ L-BFGS-B 解析梯度端到端解码，取消原启发式 `α` 网格。
   - **滚动验证、消融与失败案例**：在 1–11 月（333 天）按时间做 7 折扩窗验证（175 天），**`TimeXer-HMM`** 主验证 **`2.7443%`**（白天 `5.2167%`、B1 `2.8315%`、B2 `2.3637%`），四项指标全部第一；较官方岭回归基线（`3.2488%`）净降 **`0.5045 pp`（−15.5%）**，较两阶段条件 HMM（`2.7651%`）净降 **`0.0208 pp`**（7 日块自助法 95% CI `[−0.0387, −0.0041]`，**6/7 折胜出**），较第二题直搬 `RidgeNWP / LGBMNWP`（`3.3399% / 3.3815%`）显著更优，**H1 获支持**。消融证实：去门控拼接仅降 `0.0052 pp` 且跨 0 不显著，而本文相对无门控拼接净降 **`0.0155 pp`**（CI `[−0.0305, −0.0005]`，6/7 折胜）；失败案例“原始功率直接入 HMM 发射”恶化至 `2.7844%`（7/7 折全输），“含温与滞后功率”过拟合大站 C 站至 `2.7688%`，4 态 HMM（`2.7859%`）与连续卡尔曼滤波（`2.9983%`）均落后，**H2 获支持**。机理拆分显示增益集中于波动最剧烈的**多云态**（`4.0287% → 3.9848%`，**−0.0439 pp**），正午 12–14 时低估偏置收窄 **25.6%**（`−1.48% → −1.10%`）。
   - **接口实现与本地自测**：严格按学生包 `README.md` 实现 `solution.py`（全部盲测样本共用同一套算法，未改 `run.py`）；F5 B2（267 例）逐点最大差 `1.28×10⁻¹⁰ MW`，防未来泄漏与乱序还原严格 `0.0 MW`，夜间/越界/单调违背 `0/0/0`；单线程全年 365 天拟合 + 36 次预测仅 **`4.09 s`**（提速 **2.7 倍**）。12 月 4 天 12 例本地自测 **`1.9959%`**（较 `SeasonalNaive` `2.4727%` 降 **`19.3%`**，其中 A 站 `1.3729%`；主要正偏在 `12-07` B/C 站，样本少不代表完整冬季盲测）。

## 目录结构

| 路径 | 说明 |
|---|---|
| `stochastic_process_final/Wanxiang_PV_Student/` | 课程原版入口 `run.py` 与第三题定稿 `solution.py`（TimeXer-HMM） |
| `stochastic_process_final/q1_q2_pvod/` | 第一、二题复现脚本、分组与误差分析结果 |
| `stochastic_process_final/q3_hmm/` | 第三题实验脚本（含 `exp_q3_joint_timexer.py`）、统计结果（JSON/CSV）与验证代码 |
| `stochastic_process_final/report/` | 11 页实验报告源码、DOCX 与 PDF |
| `stochastic_process_final/slides/` | **18 页大字号 PPTX**、PDF 同风格英文 Pipeline 图、构建脚本及两份讲稿 |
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
solution validation nMAE = 1.9959%
```
