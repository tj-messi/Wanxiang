# 《随机过程》课程期末小组作业

**基于随机过程建模的光伏功率预测与分析**

- **提交日期**：2026-12-23
- **GitHub 账号**：[tj-messi](https://github.com/tj-messi)
- **本组仓库**：[tj-messi/Wanxiang](https://github.com/tj-messi/Wanxiang)（Fork 自 [SLAI-wanxiang-automl/Wanxiang](https://github.com/SLAI-wanxiang-automl/Wanxiang)）

---

## 小组成员与分工

| 姓名 | 学号 | 分工 |
|---|---|---|
| 朱俊泽 | 2351114 | 第一题工作流复现、第二题多方法对比与误差分析、第三题自主建模与算法实现、实验报告与汇报主笔 |
| 项文涛 | 2251928 | 部分实验结果与展示可视化 |
| 程嘉豪 | 2553573 | 部分代码复核、实验结果与文档 Review |

---

## 核心交付材料

- **实验报告（PDF）**：[随机过程期末作业报告.pdf](stochastic_process_final/report/随机过程期末作业报告.pdf)
- **实验报告（DOCX）**：[随机过程期末作业报告.docx](stochastic_process_final/report/随机过程期末作业报告.docx)
- **课堂汇报 PPT（17 页）**：[随机过程期末汇报.pptx](stochastic_process_final/slides/随机过程期末汇报.pptx)
- **汇报讲稿**：[口语化讲稿](stochastic_process_final/slides/speech_8min_oral.md) · [零基础解释讲稿](stochastic_process_final/slides/speech_8min_glossary_guide.md)
- **第三题定稿代码**：[solution.py](stochastic_process_final/Wanxiang_PV_Student/solution.py)
- **完整实验与复现说明**：[stochastic_process_final/README.md](stochastic_process_final/README.md)

---

## 三题内容与核心结果

> 注：第一、二题相对误差以训练集历史峰值（`5.125781`）为分母；第三题误差以各站装机容量（`8/15/25 MW`）为分母，两类百分比不跨题混比。

1. **第一题：基线模型复现与时间序列滚动预测**  
   基于 PVOD `station00.csv`（截断缺口后保留 `15,802` 个连续点，每 15 分钟采样，按时间 `6:2:2` 切分，仅使用过去 7 天纯历史功率预测未来 96 步），复现 `SeasonalNaive` / `AutoRidge` / `AutoLGBM`。`AutoRidge` 在验证集与测试集均排第一，测试 MAE 为 **`0.350358`**（较 `SeasonalNaive` 降 **`6.0%`**），测试 RMSE 为 **`0.697265`**。

2. **第二题：多方法比较与误差分析**  
   严格沿用第一题的 32 个冻结测试窗口，以训练集相邻两日预报光照总和绝对差中位数 `709.28` 分组（小变化组 8 窗 / 大变化组 24 窗，预报数据仅用于事后分组、不输入模型）。小变化组按 MAE 出现反转，`SeasonalNaive` 更低（`0.1359` vs `0.1481`），但按 RMSE 仍由 `AutoRidge` 领先（`0.2995`）；大变化组 `AutoRidge` 双指标全胜（MAE `0.4178`、RMSE `0.7863`）。典型突变日 `2019-06-07`（光照骤增，真实均值 `1.421` vs 纯历史预测 `0.695`）清晰揭示了纯历史外推的天花板。

3. **第三题：引入次日预报的自主建模与验证**  
   在模拟三站数据（`8 / 15 / 25 MW`）上全程隔离 12 月，仅在 1–11 月（333 天）做数据分析与滚动验证，构建零黑箱树的纯生成式方案：**三参数物理转换函数 + 折内 z-score 标准化三态共享一阶隐马尔可夫模型（7 步因果前向滤波） + 单参数平滑**。
   - **7 折扩窗主验证（175 天）**：误差 **`2.7651%`**，7/7 折胜岭回归基线（`3.2488%`，净降 `0.4837` 个百分点，相对降 **`14.9%`**）；89 天长期冻结回测 **`2.3970%`**。
   - **工程效率与稳定性**：全年 365 天拟合加 36 次预测默认耗时 **`10.90 s`**（单线程 **`11.07 s`**）；篡改目标日实测与乱序调用输出差严格为 **`0.0 MW`**，21/21 组物理单调性零违背。
   - **12 月单次工程检查（非正式盲测）**：仅含 4 天 12 例已接触样本，`solution validation nMAE = 1.9778%`（较 `SeasonalNaive` `2.4727%` 降 `20.0%`），不参与调参或改选。

---

## 目录结构

| 路径 | 说明 |
|---|---|
| `stochastic_process_final/Wanxiang_PV_Student/` | 课程原版评估入口 `run.py` 与第三题定稿 `solution.py`（补入 `train.csv` 即可运行） |
| `stochastic_process_final/q1_q2_pvod/` | 第一、二题复现脚本、场景分层与误差分析结果 |
| `stochastic_process_final/q3_agy/` | 第三题完整实验脚本、统计验证 JSON/CSV、健康审计与工程验收脚本 |
| `stochastic_process_final/report/` | 11 页同济模板实验报告源码、DOCX 与 PDF |
| `stochastic_process_final/slides/` | 17 页通用术语版 PPTX、配图、构建脚本及口语/解释双份讲稿 |
| `stochastic_process_final/figures/` | 实验报告配图（PNG / PDF） |

---

## 运行环境与快速复现

- **核心依赖（纯 CPU）**：Python 3.10+、`numpy`、`pandas`、`scipy`、`scikit-learn`
- **文档构建依赖（可选）**：`matplotlib`、`python-docx`、`python-pptx`、`lxml`、`Pillow`、`PyMuPDF`、`pywin32`（配合桌面 WPS）

将课程提供的 `train.csv` 放入 `stochastic_process_final/Wanxiang_PV_Student/` 后运行：

```bash
cd stochastic_process_final/Wanxiang_PV_Student
python run.py
```

预期输出：

```text
SeasonalNaive validation nMAE = 2.4727%
solution validation nMAE = 1.9778%
```

> 完整从头复现步骤见 [stochastic_process_final/README.md](stochastic_process_final/README.md)。
