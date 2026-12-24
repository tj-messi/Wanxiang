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

- **研究问题与假设**：已知次日天气预报与前 7 天观测后，HMM 能否做跨模态联合预测？**假设 H1**：TimeXer-HMM 联合预测优于两阶段条件 HMM（`2.7651%`）；**假设 H2**：隐状态门控交互是核心机制，优于无门控拼接及原始功率入 HMM。
- **天气信息利用**：充分利用接口提供的全部气象变量——过去 7 天实测与预报的辐照、温度（`lmd_ghi/temp`、`nwp_ghi/temp`）及预测日 `nwp_ghi/temp`，贯穿三参数物理映射、晴空包络去周期、4 维三态 HMM 前向滤波与 10 维季节不变外生多尺度片元。
- **文献借鉴与独立工作**：主借鉴 Wang et al. (2024) TimeXer（NeurIPS 2024）的全局内生令牌与外生多尺度片元交互范式，辅助借鉴 Perez et al. (2018) FiLM（AAAI 2018）条件门控、Rabiner (1989) HMM 前向滤波/EM 与 Koenker & Bassett (1978) L1 中位数回归；本组独立完成解析化迁移至小样本三态共享 HMM、10 维季节不变片元设计、40 维分层门控 Charbonnier L1 优化器、完整消融/失败案例与接口实现。
- **定稿算法与接口（本组独立 v2 升级）**：`Wanxiang_PV_Student/solution.py` 实现单文件原创模型 `SpectralBayes_HMM_OUWiener`（不引用任何其他小组作业代码，仅依赖 `numpy`、`pandas`、`scipy`、`scikit-learn`）：
  1. **非对称分位数天文晴空包络**：滚动 29 天 98.5% 分位初始化 + 高辐照日非对称 pinball 拟合季节变化昼长与晴空峰值；
  2. **频谱-温光耦合 Bayes 因子融合 3 态 HMM**：在 3 态高斯混合隐马尔可夫模型（Empirical Bayes 收缩的逐站转移矩阵 + 因果 7 步前向滤波）上，利用晴空归一化对数透射率与去日温谐波序列提取 31 维气象/频谱耦合特征（含 4 频带 FFT 能量、多尺度差分粗糙度、昼夜温差与日内温光斜率/R²），融合二次多项式逻辑回归与 3 种子 MLP 后验似然比 `P(S|F)/P(S)` 做严格贝叶斯更新；
  3. **昼间掩码 OU/Wiener 多尺度平滑与状态条件校准**：仅在有效日照时隙上施加指数核（`ρ ∈ {0.60, 0.85, 0.94}`）平滑，配合状态条件逐时隙温度偏差回归；
  4. **功率空间精确高斯混合中位数解码**：5 点 Gauss-Hermite 数值积分纳入乘性功率噪声，反解光伏三参数热-光响应二次方程并向量化二分求 L1 最优中位数，夜间严格置零。
  原版 `TimeXer-HMM` 研究版归档于 `q3_hmm/solution_hmm.py`，新定稿归档于 `q3_hmm/solution_spectral_bayes_hmm.py`；`fit/predict` 接口与原版 `run.py` 均保持不变。
- **1–11 月滚动验证与对比（严禁泄漏 12 月）**：在与 `TimeXer-HMM` 完全同口径的 7 折扩窗 175 天滚动验证（`FOLD_STARTS=[109,141,173,205,237,269,301]`）上：官方岭回归基线 `3.2488%`，原两阶段条件 HMM `2.7651%`，上一版 `TimeXer-HMM` `2.7442%`，**新定稿 `Spectral-Bayes HMM + Masked-OU Wiener` 降至 `2.3973%`**（7/7 折全胜 `TimeXer-HMM` `−0.3470 pp`，95% CI `[−0.4682, −0.2214]`；白天 `4.5570%`，B1 短窗 `2.4246%`，B2 长窗 `1.9735%`，正午低估从 `−1.48%` 收窄至 `−0.65%`）。消融表明去掉频谱 FFT 与非线性 Bayes 因子后显著恶化至 `2.5058%`（`−0.1086 pp`，6/7 折胜，CI 不跨 0）。
- **复现实验、随机种子与运行效率**：固定随机种子 `GaussianMixture(random_state=42)`、`MLP_SEEDS = (11, 29, 47)`（第一题 `seed=42`）。单线程全年 365 天拟合 + 36 例模拟盲测耗时 **`4.46 s`**（`fit 4.05 s + pred 0.42 s`，全部有限、无负值、无超装机、夜间严格 `0.0`），模型可 pickle 序列化（`163,504` 字节），防泄漏与乱序还原严格 `0.0 MW`。
- **开发自测（原版 `run.py`）**：固定课程驱动下 12 月 12 例本地开发自测输出 `SeasonalNaive validation nMAE = 2.4727%`，**`solution validation nMAE = 1.3842%`**（单线程 BLAS 下 `1.3770%`，差异 `0.0072 pp` 源于 BLAS 浮点归约顺序；较朴素基线降 `44.0%`，较上一版 `TimeXer-HMM 1.9959%` 降 `0.6117 pp` / `−30.6%`）。该分数是公开开发切分的本地验证结果，不等同于教师端盲测成绩。
- **同步状态**：11 页实验报告（`report/随机过程期末作业报告.pdf/.docx`）、配套图表（`figures/fig3`、`fig4`）及 17 页汇报材料（`slides/随机过程期末汇报.pptx`）已全部同步统一至 **`Spectral-Bayes HMM + Masked-OU Wiener`**。

## 目录结构

```text
stochastic_process_final/
├── README.md                  # 总说明：环境、复现命令与随机种子
├── report/                    # 【实验报告】11 页同济模板报告 DOCX / PDF 与构建脚本
├── slides/                    # 【汇报 PPT】17 页 PPTX、配图、构建脚本及口语/术语讲稿
├── Wanxiang_PV_Student/       # 【第三题接口】solution.py、原版 run.py、requirements.txt、README.md
├── q1_q2_pvod/                # 【第一、二题】PVOD 切分、复现脚本、场景分组与误差分析表
├── q3_hmm/                    # 【第三题实验】滚动验证、消融、工程校验 JSON/CSV 与画图脚本
└── figures/                   # 报告配图（图 1–图 4，PNG / PDF）
```

> 注：压缩包与仓库均不包含课程数据集 `train.csv`；本地运行时请将其放入 `Wanxiang_PV_Student/` 目录。

| 目录 | 对应提交项 | 说明 |
|---|---|---|
| `Wanxiang_PV_Student/` | 可运行代码 + 依赖说明 | 课程原版评估入口 `run.py`、`requirements.txt`、`README.md` 与第三题定稿 `solution.py` |
| `q1_q2_pvod/` | 可运行代码 | 第一、二题 PVOD 数据切分、复现脚本、场景分组与误差分析表 |
| `q3_hmm/` | 可运行代码 | 第三题完整实验脚本、统计结果 JSON/CSV、健康检查与画图脚本 |
| `figures/` | 报告配图 | 实验报告配图（PNG / PDF） |
| `report/` | 实验报告 | 11 页同济模板实验报告源码、DOCX 与 PDF |
| `slides/` | 汇报 PPT | 17 页汇报 PPTX、配图、构建脚本及口语/术语解释讲稿 |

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
solution validation nMAE = 1.3842%
```

## 从头复现实验与文档

```powershell
# 1. 第二题 5 方法 × 2×3 交叉场景复现（需在 q1_q2_pvod\.cpu 环境运行）
python -X utf8 q1_q2_pvod\run_q2_v3_2x3.py

# 2. 第三题 1-11 月探索性分析、滚动验证、Q2 直搬对照与打包测试
python q3_hmm\eda_stochastic.py
python q3_hmm\run_experiments.py
python -X utf8 q3_hmm\eval_q2_transfer.py
python -X utf8 q3_hmm\eval_q3_spectral_bayes.py
python -X utf8 q3_hmm\verify_spectral_bayes_solution.py
python q3_hmm\verify_solution.py --step 2a
python q3_hmm\verify_solution.py --step 2b-default
python q3_hmm\verify_solution.py --step 2b-single
python q3_hmm\verify_solution.py --step 2c

# 3. 重新生成图表、报告与 PPT
python -X utf8 q3_hmm\make_figures.py
python -X utf8 report\make_fig2_q2_v2.py
python -X utf8 report\make_fig3_fig4_spectral_bayes.py
python -X utf8 report\build_report.py
python -X utf8 slides\make_chart_q1_data.py
python -X utf8 slides\make_charts_mas.py
python -X utf8 slides\make_charts_warm_deck.py
python -X utf8 slides\make_q3_spectral_charts.py
python -X utf8 slides\build_deck_with_toc.py slides\deck_spec.json -o "slides\随机过程期末汇报.pptx" --theme tongji_academic
python -X utf8 slides\render_pptx_wps.py "slides\随机过程期末汇报.pptx" --outdir "slides\preview_slides_v19" --dpi 150 --keep-pdf --engine wps
```

- **核心依赖（纯 CPU）**：`numpy`、`pandas`、`scipy`、`scikit-learn`
- **文档构建依赖（可选）**：`matplotlib`、`python-docx`、`python-pptx`、`lxml`、`Pillow`、`PyMuPDF`、`pywin32`（配合桌面 WPS）
