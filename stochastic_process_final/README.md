# 随机过程期末作业：次日光伏功率预测

## v4.1 P3 最终交付口径

本版本正式采用已锁定并独立审计通过的三元等权融合 `P3 = (G0 + T0 + L0) / 3`，并将其逐字节写入 `Wanxiang_PV_Student/solution.py`。`G0` 是三态 HMM 后验下的 `k_day` 条件中位数物理映射；`L0` 是按预注册等权纳入的第三个异构预测器，不称“方差缓冲”。

- `solution.py` / `solution_v41_p3.py` SHA-256：`0c67a703436cd5b358362c9a6e05fa248c2abf4113320f335b904e12e8ba1b71`
- 表 A / B1 / B2（1–11 月）：`2.8090%` / `2.7554%` / `2.4221%`；相对 C6 表 A 下降 `0.1044 pp`，7/7 折全胜。
- B2 A 站相对 C6 恶化 `+0.0244 pp`，距 `+0.0300 pp` 护栏余 `0.0056 pp`；`L0_Alone` 在 B2 劣于 C6 `+0.0418 pp`。
- `run.py` SHA-256：`707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d`；`train.csv` SHA-256：`31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a`。
- 12 月仅作一次工程终检：P3 `1.8139%`，优于原版 `1.8383%`，但高于 C6 `1.7658%`，不参与改选；正式盲测结果未知。
- 全年工程验收：默认 `14.70 s`、单线程 `14.76 s`，36 例接口、边界、夜间置零、输入不变和逆序一致性全部通过。

汇报日期：2026-12-23  
GitHub 个人账号：[tj-messi](https://github.com/tj-messi)  
Fork 仓库：[tj-messi/Wanxiang](https://github.com/tj-messi/Wanxiang)  
成员：朱俊泽（学号：2351114）  
分工：路线 B 工作流复现、PVOD 多方法场景对比与误差分析、第三题自主研究与算法实现、实验报告撰写与汇报制作。

[实验报告 PDF](report/随机过程期末作业报告.pdf) · [可编辑 DOCX](report/随机过程期末作业报告.docx) · [课堂汇报 PPTX](slides/随机过程期末汇报.pptx) · [第三题代码](Wanxiang_PV_Student/solution.py)

汇报共 15 页，前 14 页按 420 秒安排，第 15 页供答辩，逐页口播稿在演讲者备注中。报告与演示文稿从 `team.json` 读取团队信息；P09 展示 v2 → v3 C6 → v4 HMM/X5 熔断 → v4.1 P3 管线，P12–P15 展示工程终检、护栏风险与盲测边界。

## 文件与结果

| 目录 | 入口与数据 |
|---|---|
| `q1_q2_pvod/` | `setup_env.py`、`run_pvod.py`、`analyze.py`；`outputs/q1`、`outputs/q2` 保存上游输出；`tables/` 为同窗对比表；`logs/` 与 `cpu-wheels.txt` 记录实测环境。 |
| `Wanxiang_PV_Student/` | 课程原版 `run.py`、未改动的 `train.csv` 与正式 P3 `solution.py`。`run.py` 和 `train.csv` 保持原字节。 |
| `q3_experiments/` | v2 `M0–M4` 消融、接口核验与冻结结果。 |
| `q3_boost/` | Step 1 EDA、v3 契约实验、Bugfix 前后备份与 C6 审计证据。 |
| `q3_v4_1/` | v4.1 实验、P3 独立脚本、1–11 月锁模包、审计 JSON/CSV；发布包排除 `stage2_public_sandbox/`。 |
| `figures/` | `make_figures_codex.py` 从冻结 CSV 重画 4 组 300 DPI PNG、矢量 PDF 和演示分图，`diagnostics.json` 保存逐日配对、删折、删窗与置零复算。 |
| `figures/ppt_diagrams/` | P03 任务输入输出 `fig_ppt_task_io_codex`、P04 路线 B `fig_ppt_q12_pipeline_codex`、P09 双支路消融 `fig_ppt_q3_pipeline_codex`，各有 PNG 与矢量 PDF。 |
| `report/`、`slides/` | 构建脚本、正式文档。重建后可在 `page_previews/` 和 `preview_slides/` 查看 WPS 渲染结果。 |

Q1 测试 MAE：AutoRidge 0.350358，SeasonalNaive 0.372719。Q2 的 AutoLGBM 原始 MAE 0.902125，负值置零 0.841281 仅用于事后分析。PVOD 的相对误差分母是训练峰值 5.125781。Q3 的 nMAE 以 A/B/C 站容量 8/15/25 MW 为分母，含夜间，三站等权。不能跨题直接比较归一分数。

Q3 选模顺序为 v2 消融、v3 C6、v4 HMM/X5 因果审计、v4.1 P3 锁模与唯一一次 12 月工程终检。公开终检没有用于调整模型；正式盲测结果未知，1–11 月内部筛选区间未覆盖冬季。`q3_v4_1/v41_summary.json`、`v41_decision.json`、`v41_stage2_lock.json` 和 `v41_stage2_result.json` 记录实验、锁定等价性、审计与工程检查；`q3_boost/` 与 `q3_experiments/results/` 保留历史证据。

## 只检查定稿

以下 PowerShell 命令从本文件所在目录执行，实验环境为 Windows 11、Python 3.12.4 x64、CPU。先放好 `train.csv`（105,120 行，SHA-256 `31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a`）。已有第一、二题 `.cpu` 时也可用其中的解释器。定稿只通过参数接收训练表和目标日预报，不需要实验模型文件或网络。

```powershell
python -m venv .q3
.\.q3\Scripts\python.exe -m pip install -r q3_experiments\requirements.txt
Push-Location Wanxiang_PV_Student
..\.q3\Scripts\python.exe run.py
Pop-Location
```

## 从头复现实验

仅在新工作目录执行。按上表保留源码、依赖清单、原版备份及学生包，不要把已有 `outputs/`、`results/` 或虚拟环境复制到新目录。脚本会拒绝覆盖已有阶段。若仅核对已归档材料，跳至“重建文档”。

### Q1 与 Q2

数据在固定提交的 `Wanxiang/packages/energy-expert/dataset/PVOD/station00.csv`。运行时使用 `uv.lock` 的 45 个 CPU 包，非全量开发环境。NumPy 1.26.4、pandas 2.1.4、SciPy 1.15.3、scikit-learn 1.6.1、MLForecast 1.0.2、StatsForecast 2.0.2、LightGBM 4.6.0。具体 wheel 与哈希见 `cpu-wheels.txt`。

```powershell
Push-Location q1_q2_pvod
git -c core.autocrlf=false clone https://github.com/SLAI-wanxiang-automl/Wanxiang.git Wanxiang
git -C Wanxiang switch --detach 065315cc5542dcdc6963332a47c5f21e691dbae8
python -m pip install --target .tools uv==0.14.0 packaging==24.2
$env:PYTHONPATH=(Resolve-Path .tools).Path
python setup_env.py cpu
.\.cpu\Scripts\python.exe run_pvod.py smoke
.\.cpu\Scripts\python.exe run_pvod.py q1
.\.cpu\Scripts\python.exe run_pvod.py q2
.\.cpu\Scripts\python.exe analyze.py
Pop-Location
```

实际机器下载超时，改用 `python setup_env.py mirror` **替代** `cpu` 那一步，依赖本机 Git curl 路径，校验相同 SHA-256。完整上游调用见 `logs/*.json`。两题均为 `--h 96 --step 96 --context 672 --season-length 96 --num-samples 3 --plot --plot-seed 42`。Q1 使用 `--models SeasonalNaive AutoRidge --top-k 2 --output outputs/q1`；Q2 使用 `--models SeasonalNaive AutoRidge AutoLGBM --top-k 3 --output outputs/q2`。搜索种子 0，绘图种子 42。实测耗时分别为 78.53、287.97 秒。多模型表剔除集成行，`test_scores.csv` 只含验证冠军。

### Q3 八模型复现

复用上面建立的 `.q3`，或改用 `..\q1_q2_pvod\.cpu\Scripts\python.exe`。依赖版本与 Q1 的前四个科学计算包相同。固定树种子 42，HMM 确定性初始化，开发折比较 K=2、3、4。不要用公开分数改选。各阶段协议详见 `q3_experiments/README.md`。

```powershell
Push-Location q3_experiments
..\.q3\Scripts\python.exe -B experiment.py dev
..\.q3\Scripts\python.exe -B experiment.py replay
..\.q3\Scripts\python.exe -B experiment.py public
..\.q3\Scripts\python.exe -B verify.py
Pop-Location
```

报告中的 M4 转移矩阵与 TV 来自独立核验者对 96 天回放的诊断，不从功率预测倒推。A/B/C 对角均值 0.760/0.639/0.738，后验 TV 均值 0.261/0.244/0.287。C 站回放偏差逐点值 −2.02924954%，保留四位小数为 −2.0292%。`verify.py` 逆序调用不同站日样本，单日预报的 96 行始终按时间升序排列。

## 重建文档

文档环境独立于实验环境。使用 Python 3.12.4、NumPy 1.26.4、pandas 2.2.2、Matplotlib 3.8.4、python-docx 1.2.0、python-pptx 1.0.2、lxml 5.2.1、Pillow 13.0.0、PyMuPDF 2.0、pywin32 305.1。需微软雅黑、宋体、Calibri、Cambria Math 与注册了 Kwps、KWPP COM 的桌面 WPS。无需重跑实验。

`report/` 内含同济报告模板和原生公式工具 `omml_utils.py`。演示导出工具为 `slides/render_pptx_wps.py`。

汇报构建默认使用已归档的三张流程图。要从原始观测重新绘制，先补好学生包 `train.csv`，并保留本 Fork 的 `packages/energy-expert/` 或上文的 `q1_q2_pvod/Wanxiang/`，再执行 `python -X utf8 figures\ppt_diagrams\make_ppt_diagrams_codex.py`。仅重建演示时从下方 `build_slides.py` 一行开始，报告保持不变。

```powershell
python -X utf8 figures\make_figures_codex.py
python -X utf8 report\build_report.py
python -X utf8 slides\build_slides.py
python -X utf8 slides\render_pptx_wps.py "slides\随机过程期末汇报.pptx" --outdir "slides\preview_slides" --dpi 150 --keep-pdf --engine wps
python -X utf8 inspect_codex.py
python -X utf8 package_codex.py --check
```

`build_report.py --docx-only` 可跳过 WPS。报告构建使用只读临时副本，页数不符时停止，须核查目录；演示脚本保留 PDF 供字体检查。`inspect_codex.py` 还核对原驱动、定稿哈希及备注字体。`package_codex.py` 生成包含复核预览的 `WORK-12_review.zip`，不含原始训练 CSV、上游源码仓库或本机环境。

## 提交前

- [ ] 确认最终成员名单与实际分工。如需增补成员，同步更新 `team.json` 和 README，重建两份文档并核对封面分页。
- [ ] 逐页检查 WPS 导出，确认演示备注和时间，核对截至提交时的课程要求。
- [ ] 检查原版 `run.py`、定稿 `solution.py`、实验脚本、依赖和复现路径；按课程授权范围处理数据，勿上传虚拟环境、私有目录或原始课程压缩包。
- [ ] 小组确认后整理一份提交压缩包，上传小组 Fork 并在 2026-12-23 17:00 前将仓库链接发送给助教。复核包不代表已经提交。
