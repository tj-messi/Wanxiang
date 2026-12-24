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

- **课程提交压缩包**：[随机过程期末作业_朱俊泽_项文涛_程嘉豪.zip](随机过程期末作业_朱俊泽_项文涛_程嘉豪.zip)（按课程要求打包实验报告、三题可运行代码、原版 `run.py`、依赖与运行说明及 17 页汇报 PPT，不含 `train.csv`）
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

2. **第二题：五方法 × 2×3 交叉场景对比与误差分析（接入同一 Agentic Workflow）**  
   彻底弃用 `SeasonalNaive`，在同一个 `train_validation_test()` 流水线内接入 **3 个基础纯历史模型**（`RidgeHist`、`Theta`、`LGBMHist`）及 **2 个严格因果天气融合模型**（`RidgeNWP`、`LGBMNWP`，仅读最近 D 天历史功率与次日 7 列 NWP 预报，不读未来实测气象）。统一 `60/20/20` 切分与次日 `h=96` 预测，将 **天气变化**（平稳 8 窗 / 剧烈 24 窗，训练集日差中位数 `709.28`）与 **输入历史窗口**（小窗 3 天 `288` 步 / 中窗 6 天 `576` 步 / 大窗 14 天 `1,344` 步）交叉为 **6 个场景（共 30 格）**：
   - **完整误差矩阵（MAE）**：`RidgeNWP` 六格全胜——平稳 `0.1756 / 0.1442 / 0.1517`，剧烈 `0.3218 / 0.2960 / 0.2933`（6 天中窗已吃掉主要增益，14 天剧烈天较纯历史最优降 **`22.8%`**）；`LGBMNWP` 紧随（平稳 `0.3242 / 0.2120 / 0.1660`，剧烈 `0.3309 / 0.3195 / 0.3204`）。纯历史中，`Theta` 呈现“短窗崩溃（`1.4351 / 1.1974`）→ 14 天逆袭成纯历史第一（全测 `0.3342`）”；`LGBMHist` 呈 U 型过拟合拐点（6d 最优 `0.2253 / 0.3852`，14d 退化至 `0.3482 / 0.4479`）；`RidgeHist` 小窗最稳（全测 `0.3854`）。
   - **双典型大误差剖析与适用条件**：`2019-06-07` 骤晴日（预报准确），6d 中窗下 `RidgeNWP` 较纯历史 `0.470` 直降 **`62.4%`** 至 `0.177`；而 `2019-06-06` NWP 预报低估辐照 `2,117` 时，纯历史 `6d/14d`（`0.391–0.478`）反而胜过 `NWP`（`0.610–0.645`），直接引出第三题三态 HMM 历史状态纠偏。
   - **复现脚本**：`q1_q2_pvod/nwp_workflow_models.py` + `q1_q2_pvod/run_q2_v3_2x3.py`（结果表位于 `q1_q2_pvod/tables/q2_v3/`）。

3. **第三题：Spectral-Bayes HMM + Masked-OU Wiener 原创预测模型**  
   - **算法与独立实现**：在 `stochastic_process_final/Wanxiang_PV_Student/solution.py` 中从零原创实现单文件纯 CPU 模型 `SpectralBayes_HMM_OUWiener`（仅依赖 `numpy`、`pandas`、`scipy`、`scikit-learn`，不引用任何其他小组作业代码），包含四阶段改造：
     1. **非对称分位数晴空包络**：滚动 29 天 98.5% 分位初始化 + 高辐照日非对称 pinball 拟合季节昼长与晴空峰值；
     2. **频谱-温光耦合 Bayes 因子融合 3 态 HMM**：在 Empirical Bayes 收缩的逐站转移矩阵与因果前向滤波基础上，提取 31 维气象/频谱耦合特征（含 4 频带 FFT 能量、多尺度差分粗糙度、昼夜温差与日内温光斜率/R²），融合二次多项式逻辑回归与 3 种子 MLP 后验似然比 `P(S|F)/P(S)` 执行贝叶斯更新；
     3. **昼间掩码 OU/Wiener 多尺度平滑与状态条件校准**：仅在有效日照时隙上施加指数核（`ρ ∈ {0.60, 0.85, 0.94}`）平滑，并配合状态条件逐时隙温度偏差回归；
     4. **功率空间精确高斯混合中位数解码**：5 点 Gauss-Hermite 数值积分纳入乘性噪声，反解三参数热-光响应二次方程并向量化二分求 L1 最优中位数，夜间严格置零。
   - **1–11 月滚动验证与消融（`FOLD_STARTS=[109,141,173,205,237,269,301]`，175 天 × 3 站 = 525 站日）**：整体 nMAE **`2.3973%`**（白天 `4.5570%`、B1 短窗 `2.4246%`、B2 长窗 `1.9735%`、正午 12–14 时低估由 `−1.48%` 收窄至 `−0.65%`、样本外隐状态准确率 `91.8%`），**7/7 折全胜**上一版 `TimeXer-HMM`（`2.7442%`，`−0.3470 pp`，95% CI `[−0.4682, −0.2214]`）、两阶段条件 HMM（`2.7651%`，`−0.3678 pp`）与官方岭回归基线（`3.2488%`）。核心消融 `Abl_LinearNoFFT`（去除频谱 FFT 与非线性 Bayes 因子）恶化至 `2.5058%`（`−0.1086 pp`，6/7 折胜，CI 严格 `< 0`）。
   - **接口自测与工程校验**：未改动原版 `run.py`，在 12 月 12 例公开开发切分上输出 `SeasonalNaive = 2.4727%`、**`solution = 1.3842%`**（较朴素基线降 `44.0%`，单线程 BLAS 下 `1.3770%`，差异 `0.0072 pp` 源于 BLAS 浮点归约顺序；较上一版 `TimeXer-HMM 1.9959%` 降 `0.6117 pp` / `−30.6%`；仅作开发自测参考，不等同教师端盲测）。固定随机种子：`GaussianMixture(random_state=42)`、`MLP_SEEDS = (11, 29, 47)`。单线程全年 365 天拟合 + 36 例模拟盲测耗时 **`4.46 s`**，可 pickle 序列化（`163,504` 字节），防泄漏与乱序还原严格 `0.0 MW`（负值 `0`、超装机 `0`、夜间非零 `0`）。
   - **同步状态**：11 页实验报告（`report/随机过程期末作业报告.pdf/.docx`）、17 页汇报 PPTX（`slides/`）与 `solution.py` 已全部统一至 **`Spectral-Bayes HMM + Masked-OU Wiener`**。

## 目录结构

```text
Wanxiang/
├── 随机过程期末作业_朱俊泽_项文涛_程嘉豪.zip   # 按课程要求打包的一键提交压缩包（不含 train.csv）
├── packages/energy-expert/                       # 明月·万象路线 B 上游基线（第一题复现环境）
└── stochastic_process_final/                     # 期末作业完整源码与提交材料（按文件分别存放，不含 train.csv）
    ├── README.md                                 # 详细运行、复现命令与随机种子说明
    ├── report/                                   # 【实验报告】11 页 PDF / DOCX 与构建脚本
    ├── slides/                                   # 【汇报 PPT】17 页 PPTX、配图、构建脚本与两份讲稿
    ├── Wanxiang_PV_Student/                      # 【第三题接口】solution.py、原版 run.py、requirements.txt、README.md
    ├── q1_q2_pvod/                               # 【第一、二题】PVOD 复现脚本、场景分组与误差结果表
    ├── q3_hmm/                                   # 【第三题实验】滚动验证、消融、校验 JSON/CSV 与历史研究归档
    └── figures/                                  # 报告配图（PNG / PDF）
```

> 压缩包与 `stochastic_process_final/` 目录均不包含课程数据集 `train.csv`。

| 路径 | 对应课程要求 | 说明 |
|---|---|---|
| `随机过程期末作业_朱俊泽_项文涛_程嘉豪.zip` | 课程整包提交 | 一键打包 `stochastic_process_final/` 全部必需交付物（不含 `train.csv`） |
| `stochastic_process_final/report/` | 实验报告 | 11 页同济模板实验报告源码、DOCX 与 PDF（已统一至 `Spectral-Bayes HMM`） |
| `stochastic_process_final/Wanxiang_PV_Student/` | 可运行代码 + 依赖说明 | 课程原版入口 `run.py`、`requirements.txt`、`README.md` 与第三题定稿 `solution.py` |
| `stochastic_process_final/q1_q2_pvod/` | 可运行代码 | 第一、二题复现脚本、分组与误差分析结果 |
| `stochastic_process_final/q3_hmm/` | 可运行代码 | 第三题完整实验与评估脚本（含 `eval_q3_spectral_bayes.py`、`verify_spectral_bayes_solution.py`） |
| `stochastic_process_final/slides/` | 汇报 PPT | **17 页大字号 PPTX**、4 张 Q3 新版科研配图、构建脚本及两份讲稿 |
| `stochastic_process_final/figures/` | 报告配图 | 实验报告图 1–图 4（PNG / PDF） |
| `packages/energy-expert/` | 路线 B 上游基线 | 第一题 Agentic Workflow 复现入口 |

## 运行方式

需要 Python 3.10+ 及 `numpy`、`pandas`、`scipy`、`scikit-learn`（纯 CPU）。将课程提供的 `train.csv` 放到 `stochastic_process_final/Wanxiang_PV_Student/` 后运行：

```bash
cd stochastic_process_final/Wanxiang_PV_Student
python run.py
```

预期输出：

```text
SeasonalNaive validation nMAE = 2.4727%
solution validation nMAE = 1.3842%
```
