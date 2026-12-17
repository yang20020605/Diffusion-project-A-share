# A 股日线生成实验 Demo

项目用过去 60 个交易日的个股收益作为条件，生成下一交易日的收盘对数收益，并逐日滚动生成 5 日和 20 日情景。主实验比较条件 DDPM 和连续 Flow Matching。OHLC 扩展用离散头建模上下影线恰好为零的情况。

另见 [Alpha158 扩散数据增强实验](05_alpha158_augmentation/README.md)。该实验用 2015–2025 年沪深 A 股数据检验固定收益标签的扩散增强能否改善 5 日收益排序。[实验报告](05_alpha158_augmentation/report.md) 附有全截面结果和统计复核代码。

## 数据口径

- 输入使用自行准备的 `ashare_daily_2018_2025_filtered_20p5.parquet`。原实验数据包含 2,672 只股票、1,942 个交易日，全部股票纳入固定样本池。Parquet 需单独准备。
- 训练目标日期为 2018–2022 年，验证为 2023 年，测试为 2024–2025 年。历史条件可以使用起点前有效数据，标准化参数只由训练段计算。固定股票池来自全期筛选，因此这里的测试用于比较生成模型，仍带有股票池的事后筛选影响。
- 停牌、上市前、退市后等缺失仍保留为 `NaN`。收益需要相邻市场交易日均有有效成交，训练和评估只抽取特征完整的窗口。脚本直接使用源文件价格。
- 收盘收益全程采用连续生成。单日结果额外用统一的 0.01 元报价单位还原并舍入，再分前收价格区间比较零收益比例。

## 按顺序运行

将 Parquet 放在本项目的 `data/` 目录，然后在项目根目录运行以下命令。也可以用 `python 00_prepare_data.py --source "/path/to/file.parquet"` 指定其他位置。已有可用 CUDA 版 PyTorch 环境时，可以复用原解释器和环境。

```bash
python -m pip install -r requirements.txt
python 00_prepare_data.py
python 01_train_ddpm.py
python 02_train_flow.py
python 03_rollout.py
python 04_ohlc_hybrid.py
```

| 步骤 | 任务 | 默认目录和主要输出 |
| --- | --- | --- |
| 0 | 对齐面板，记录真实市场分布 | `runs/00_data/` 中的 `panel.npz`、`data_summary.json`、分布图 |
| 1 | 训练条件 DDPM，用 DDIM 生成单日收益 | `runs/01_ddpm/` 中的 `checkpoint.pt`、`training.json`、`one_day.json`、样本与图 |
| 2 | 训练连续 Flow Matching，和同起点 DDPM 比较 | `runs/02_flow/` 中的权重、训练日志和共用测试样本上的 `one_day.json`、样本与图 |
| 3 | 滚动 5 日和 20 日，对照真实路径和训练段历史片段 | `runs/03_rollout/` 中的 `rollout_summary.json`、`rollout_paths.npz` 和路径图 |
| 4 | 对照连续 OHLC 和带离散头的 OHLC，比较零影线及 20 日统计 | `runs/04_ohlc/` 中的两套权重和日志、`hybrid_summary.json`、样本与图 |

Step 1、2 和 4 默认各模型抽取最多 50,000 个训练窗口、训练 5 个 epoch。完整训练可在这三个脚本上都加 `--train-windows 0`，让每个模型使用所属训练段内的全部有效窗口。Step 1 和 Step 2 使用相同训练参数和面板。可用 `--device cpu` 或 `--device cuda` 指定设备，默认自动选择。用 `--test-windows`、`--samples`、`--sample-steps` 控制采样开销，同一次对照使用相同采样设置。

重新运行时用 `--out` 指定新目录，以保留已有产物。自定义 Step 0 的输出目录时，下游用 `--panel <目录>/panel.npz`；自定义训练目录时，Step 2 或 Step 3 用 `--ddpm`、`--flow` 指向对应的 `checkpoint.pt`。Step 4 可以直接使用 Step 0 的面板独立运行。

Step 3 的历史基线从训练段随机抽取完整连续片段，比较累计对数收益、实现波动、最大回撤、日收益尾部和绝对收益自相关。生成模型只使用起点前历史和已生成收益继续滚动。评估样本 `.npz` 中的 `indices` 两列分别是历史条件起始日期下标和股票下标，映射见 `panel.npz` 的 `dates` 和 `symbols`。
