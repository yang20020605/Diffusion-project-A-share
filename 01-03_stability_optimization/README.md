# 实验一：A 股日线生成的五次变量优化（01–08）

本目录是实验一 8 组实验的归档，按 `01`-`08` 编排。每组都保留：

- `codes/`：该组实验使用的训练/采样/评估代码与 notebook；
- `runs/`：训练日志与 `config` JSON、指标 JSON、图片，以及 `checkpoint.pt` 模型权重（每个约 0.1 MB）。

**已剔除的数据包**：所有 `.npz` 大数组文件（每组 `runs/00_data/panel.npz`，以及 `rollout_paths.npz`、`one_day_samples.npz`），共 53 个、约 904 MB。需要这些数组时，先准备原始 parquet 放到 `data/`，再运行 `codes/00_prepare_data.py` 与对应的训练/评估脚本即可重新生成。

## 8 组实验

| 目录 | 原压缩包 | 内容 |
| --- | --- | --- |
| `01_no_embargo` | `01_2015-2025 7-2-2years no embargo.zip` | 6-2-2 年划分，无 embargo 的初始基线 |
| `02_embargo_80` | `02_2015-2025 7-2-2years embargo.zip` | 变量 Ⅰ：训练/验证/测试分界处各留 80 个交易日缓冲 |
| `03_alpha_explore` | `03_alpha_explore(embargo).zip` | 变量 Ⅱ 预实验：ᾱ 下界取 0.003–0.3 共 8 档 |
| `04_alpha_0.03` | `04_alpha_0.03(embargo).zip` | 变量 Ⅱ：ᾱ 下界定为 0.03 |
| `05_sigma_explore` | `05_sigma_explore(embargo alpha_0.03).zip` | 变量 Ⅲ 预实验：尾部 σ 档位比较（3/5/6/8σ 与 ±10%） |
| `06_3sigma` | `06_3σ(embargo alpha_0.03).zip` | 变量 Ⅲ：尾部评价口径统一为 3σ |
| `07_fulltrain` | `07_fulltrain(embargo alpha_0.03 3σ).zip` | 变量 Ⅳ：训练窗口由 5 万扩到全量约 290 万 |
| `08_sampling2048` | `08_sampling2048(embargo alpha_0.03 3σ fulltrain).zip` | 变量 Ⅴ：评估/抽样起点由 128 扩到 2,048 |
