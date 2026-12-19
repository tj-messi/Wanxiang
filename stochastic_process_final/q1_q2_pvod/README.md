# PVOD 第一、二题复现

目标：在同一批滚动起点比较功率历史模型，检查预报辐照总量变化较大时的误差。只讨论该站该时段的分组结果。三法预测都不读取预报或实测气象，分组和个例核对在预测后进行。

## 运行

Windows 11，Python 3.12.4 x64，CPU，无 GPU。上游 `.python-version` 建议 3.11，`pyproject.toml` 支持 3.12。本机 `uv sync --locked --group dev` 解析了 378 包，在 20 秒下载门限终止，未完成全量开发环境同步。实际采用 `uv.lock` 中 45 个 CPU 运行依赖及原版源码，未安装其余深度学习、LLM、分布式开发组件。`cpu-wheels.txt` 列完整文件和哈希，`logs/*.json` 记录版本、实际命令、环境变量、耗时（秒）、退出码和原始数据 SHA-256。公开日志中的本机目录已替换为相对路径，`.` 指本目录。

在全新目录使用本包三个 Python 脚本；本机已有输出请勿重复运行训练，直接重算 `analyze.py` 即可。Git 仓库自带 `packages/energy-expert/dataset/PVOD/station00.csv`。附件不重复分发原始数据及虚拟环境。

```powershell
git -c core.autocrlf=false clone https://github.com/SLAI-wanxiang-automl/Wanxiang.git Wanxiang
git -C Wanxiang switch --detach 065315cc5542dcdc6963332a47c5f21e691dbae8
python -m pip install --target .tools uv==0.14.0 packaging==24.2
$env:PYTHONPATH=(Resolve-Path .tools).Path
python setup_env.py cpu
.\.cpu\Scripts\python.exe run_pvod.py smoke
.\.cpu\Scripts\python.exe run_pvod.py q1
.\.cpu\Scripts\python.exe run_pvod.py q2
.\.cpu\Scripts\python.exe analyze.py
```

本次 `uv` 直连和代理下载均超时，环境实际通过 `python setup_env.py mirror` 代替 `cpu` 步骤完成。该选项依赖本机 `D:\Git\mingw64\bin\curl.exe`，会从镜像获取相同 wheel、逐个验证官方 SHA-256 后离线安装，已有 `.wheels` 则复用。两个安装选项都执行 `uv pip check`。`setup_env.py full` 仅复现全量同步限时探测，不是运行前提。

## 协议和文件

- `run_pvod.py` 直接调用 `examples/pvod_models_pipeline.py`，通过 PYTHONPATH 指向固定提交。`smoke` 只用清洗后训练段前 1,920 点、每个搜索器 1 次试验，不纳入正式结果。正式运行 h、步长、季节周期均为 96；上下文 672；每个搜索器 3 次试验；Q1、Q2 分别取验证前 2、3 名。MLForecast 1.0.2 自带 TPE 种子 0；42 仅控制上游抽图。AutoRidge 的试验 1（从 0 编号）无可用特征，按 `mlforecast/optimization.py` 返回正无穷，未被选中。
- `load_station` 排序、去重并截取最后一次断点后的 15,802 点，无插值。按行取整分 9,481 / 3,160 / 3,161。训练内 91 窗搜索，验证、测试分别在各自起点以前的全部历史拟合一次，段内权重冻结、滚动更新可见历史；各 32 完整窗，尾部 88、89 点不计分。`origin` 为最后一个已观测点，预测从其后 15 分钟开始；日期按 CSV 原时间，不假设时区。
- `outputs/q*/` 为上游原件，包括集成行和五窗图；`test_scores.csv` 仅代表验证冠军。`tables/q*/` 是报告数据，`ranking.csv` 按验证 MAE 升序，`test_comparison_scores.csv` 仅含指定单模型。`tables/q1/single_window.csv` 取上游种子 42 所抽五窗中最早一窗，不按误差挑选。
- `tables/q2/train_thresholds.csv`：训练段内对齐测试窗口 17:45 起点的 98 个完整窗和 97 个相邻差。`windows.csv` 为测试窗标签，第一窗与紧前 96 点比较。预报 96 点求和，不换算能量；相邻和绝对差不超过训练中位数 709.28 为 small，否则 large。预报和不超过 13985.825 为 low，否则 high。`opposite.csv` 记录预报与实测变化乘积为负的窗。无预报发布时间元数据，不能据此证明气象成因。
- `paired.csv` 按起点、掩码和模型逐窗列误差。`change.csv` 是主表，`level_descriptive.csv` 仅描述。`all` 全点，`nwp_positive` 为预报正辐照点，`lmd_positive_posthoc` 为事后实测正辐照敏感性检查。每组在相同入选点上计算 MAE、均方误差开根号的 RMSE，以及 MAE 相对 SeasonalNaive 的差（负为改善），不平均分窗 RMSE。原站点 README 未给出功率单位或装机容量，`nmae_train_peak_pct` 为 MAE / 训练段最大功率 5.125781 × 100%，不是第三题的装机容量口径。
- `worst_window.csv` 按三法验证 MAE 最低者的全天测试 MAE 最大窗导出，平局取最早起点，`y` 是真实功率。`tables/summary.json` 给出两题冠军、个例起点及共有模型两次测试预测最大绝对差。`analyze.py` 重算验证和测试误差，核验时序、真实功率、点数、有限性、阈值和场景计数。

## 结果核对

三法短跑用时 24.87 秒。Q1 和 Q2 在本机并行执行，分别为 78.53 秒和 287.97 秒，包含模型搜索、评测、原图和原始表格导出。两个共有模型的测试预测完全一致。原始 CLI 未启用非负裁剪，分析也未追加。`tables/q2/power_check.csv` 列出预测范围和小于 -1e-8 的点数，阈值仅用于区分浮点噪声。AutoLGBM 的测试均值 0.370345，明显低于实测 1.223705；固定三次搜索选中的配置为 80 棵树、每树最多两叶、L1 目标。这是本轮搜索的结果，不能概括树模型的一般表现。

大变化组 AutoRidge 的 MAE 比 SeasonalNaive 低 0.033896，小变化组则高 0.012245。最大误差个例为 2019-06-07 17:45 至 06-08 17:30，相较前 96 点，预报辐照和增加 14394.16，实测辐照和增加 12843，实测平均功率从 0.897546 升至 1.421008，AutoRidge 却只预测 0.695097。该窗支持“此处模型低估了功率上升”的描述，不能单凭一个窗口认定天气变化导致误差。
