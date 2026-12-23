# 随机过程期末作业：次日光伏功率预测

## 纯 Antigravity `A2` 最终交付口径

本版本正式采用完全从零重做、经独立审计与红队门禁放行的纯生成式模型 **`A2 = HMM3_D4_GlobalWiener`**（**零树模型、零监督特征回填、零旧代码导入**），并逐字节写入 `Wanxiang_PV_Student/solution.py`。核心链路：`P_phys_3p` 三参数光伏电池热物理律 + 天文晴空包络 `G_clear` → 折内 z-score 标准化 `D4` 共享参数三态一阶 HMM（三站独立序列 Baum–Welch）→ 7 步因果前向滤波 + 目标日 2 维 NWP 边缘似然求 3 分量高斯混合条件中位数 `k_bayes_med` → 功率域 1 参数因果全局维纳收缩 `α_global`。

- `solution.py` / `solution_agy.py` SHA-256：`8271801b92060ae6ea9983b0f77098abce8527a762e6c4b638776dadf4d6c1da`
- `run.py` SHA-256：`707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d`；`train.csv` SHA-256：`31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a`（均保持原字节未改动）。
- **1–11 月内部验证（`december_rows_read=false`）**：表 A `2.7651%`（7/7 折胜 `B1_Ridge −0.4837 pp`、胜 `B3_F_Only −0.2326 pp`）、`B1_12d` `2.8661%`、`B2_89d` `2.3970%`；表 A 525 例（50,400 点）与 B2 267 例（25,632 点）全量逐点等价最大差 **`7.105×10⁻¹⁵ MW ≤ 10⁻⁹ MW`**。
- **全年 365 天工程硬验收**：默认 BLAS **`10.90 s`**、单线程 BLAS **`11.07 s`**（均 `≤ 30.0 s`）；36/36 例 `(96,)` 有限、`[0, C]` 裁剪、夜间严格 `0.0 MW`、输入不可变、打乱行序与逆序差 **`0.0 MW`**、`hmm_audit`（`raw_min_eig = 0.00248 > 10⁻³`、`raw_max_cond = 327.1 ≤ 10³`）与 3 站 `P_phys_3p` 单调复验（`0` 违背）全部通过；全年 `α_global = 0.85`。
- **12 月唯一一次未改 `run.py` 工程终检**：`SeasonalNaive validation nMAE = 2.4727%`、`solution validation nMAE = 1.9778%`（A `1.4250%` / B `1.9992%` / C `2.5091%`，误差主要源于 `12-07` B/C 正偏 `+4.58% / +5.15%`）。**仅作已接触数据上的工程终检，不参与调参或改选，正式盲测结果未知。**

### 诚实归因与边界披露

1. `A2` 的精确定义为“拟合 HMM 后验下 `k_day` 条件中位数经线性维纳收缩与热物理映射得到的纯生成式预测”，不宣称“功率槽级精确 L1 贝叶斯最优”。
2. `A2 − A1` 表 A 净降 `−0.0128 pp`（95% CI 不跨 0）中有 **`62.75%`** 来自单折 `F4`（`−0.0561 pp`），冻结秋窗 `B1/B2` 略逊纯缩放 `A1`（`+0.0021 / +0.0006 pp`），正文保留 `A1` 作精确消融行。
3. `A3 − A2`（`+0.000038 pp`）、`A3 − Diag_StateWiener`（`+0.002450 pp`）、`A6 − A5`（`−0.000163 pp`）的 95% 区间全部跨 0，属**未证实/零结论**。
4. `A4`（`0.5·A2 + 0.5·T_pool`）在 `F1/F5/F7/B1/B2` 数值更低，但表 A 劣于 `A2` `+0.0156 pp`（C 站 `+0.0802 pp`）且 `M10–M11` 负偏更大（`−0.4235%` vs `−0.3004%`），严守预注册纪律保留 `A2`。
5. `α_global` 呈现夏秋下滑、秋冬回升（`0.90 → 0.60 → 0.75 → 0.85`），提示单一全局权重存在跨季漂移风险。

---

汇报日期：2026-12-23  
小组 GitHub 账号：[tj-messi](https://github.com/tj-messi)  
Fork 仓库：[tj-messi/Wanxiang](https://github.com/tj-messi/Wanxiang)

### 小组成员与分工

| 姓名 | 学号 | 分工 |
|---|---|---|
| 朱俊泽 | 2351114 | 路线 B 工作流复现、PVOD 多方法对比与误差分析、第三题自主建模与算法实现、实验报告与汇报主笔 |
| 项文涛 | 2251928 | 部分实验结果与展示可视化 |
| 程嘉豪 | 2553573 | 部分代码复核、实验结果与文档 Review |

[实验报告 PDF](report/随机过程期末作业报告.pdf) · [可编辑 DOCX](report/随机过程期末作业报告.docx) · [课堂汇报 PPTX](slides/随机过程期末汇报.pptx) · [第三题定稿代码](Wanxiang_PV_Student/solution.py)

课堂汇报 PPT 共 **17 页通用术语版**（含 1 页总目录与 4 页章节高亮导引，面向人工智能与随机过程通用视角），配套 [口语化讲稿](slides/speech_8min_oral.md) 与 [零基础解释讲稿](slides/speech_8min_glossary_guide.md)。

## 目录结构

| 目录 | 说明 |
|---|---|
| `Wanxiang_PV_Student/` | 课程原版 `run.py` 与正式交付的纯生成式 `A2` `solution.py`（补入课程 `train.csv` 即可运行）。 |
| `q1_q2_pvod/` | 第一、二题 PVOD 路线 B 复现脚本、上游输出、场景分层与配对误差表。 |
| `q3_agy/` | 纯 Antigravity 第三题完整证据链：`eda_stochastic.py` / `eda_summary.json`、`exp_agy.py` / `summary_agy.json` / `decision_agy.json` 与 9 份 CSV、`solution_agy.py`、`verify_stage2_agy.py`、`stage2_*.json`、`hmm_matrix_agy.json`、`make_figures_agy.py`、`audit_delivery_agy.py`（发布包与仓库排除 `stage2_sandbox/`）。 |
| `figures/` | `fig1` / `fig2`（Q1/Q2 保留未改）与 `fig3` / `fig4`（纯 `q3_agy/` JSON 驱动，300 DPI PNG + 矢量 PDF）。 |
| `figures/ppt_diagrams/` | P03 `fig_ppt_task_io_agy_final`、P04 `fig_ppt_q12_pipeline_codex`、P09 `fig_ppt_q3_pipeline_agy_final`（PNG + PDF）。 |
| `report/`、`slides/` | 11 页同济模板报告（含原生 OMML 公式）与 17 页通用术语版 WPS 演示文稿（含目录导引构建脚本、6 张通用科研配图及配套口语/解释讲稿）。 |

## 只验定稿（无需重跑实验）

先将课程学生包 `train.csv`（105,120 行，SHA-256 `31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a`）放入 `Wanxiang_PV_Student/`，再在 PowerShell 执行：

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
# Step 1: 1–11 月从零随机过程法医级 EDA（严禁读 12 月）
python q3_agy\eda_stochastic.py

# Step 2: 1–11 月全量预注册实验、7 折与冻结回放、同步块自助法与硬审计
python q3_agy\exp_agy.py

# Step 3: Stage 2 全量等价（2A）、双环境 365 天验收（2B）与单次沙箱终检（2C）
python q3_agy\verify_stage2_agy.py --step 2a
python q3_agy\verify_stage2_agy.py --step 2b-default
python q3_agy\verify_stage2_agy.py --step 2b-single
python q3_agy\verify_stage2_agy.py --step 2c

# Step 4: 纯 JSON/CSV 重建 Q3 图表、11 页报告与 17 页 WPS PPTX
python -X utf8 q3_agy\make_figures_agy.py
python -X utf8 report\build_report.py
python -X utf8 slides\make_charts_universal.py
python -X utf8 slides\build_deck_with_toc.py slides\deck_spec.json -o "slides\随机过程期末汇报.pptx" --theme tongji_academic
python -X utf8 slides\render_pptx_wps.py "slides\随机过程期末汇报.pptx" --outdir "slides\preview_slides_v2" --dpi 150 --keep-pdf --engine wps
python -X utf8 q3_agy\audit_delivery_agy.py --zip
```

> 依赖：实验仅需 `numpy / pandas / scipy / scikit-learn`（纯 CPU）；文档构建另需 `matplotlib / python-docx / python-pptx / lxml / Pillow / PyMuPDF / pywin32` 与桌面 WPS（`Kwps` / `KWPP` COM）。
> 早期历史探索目录均不在本次交付结论与发布范围内，仅在本机留档。
