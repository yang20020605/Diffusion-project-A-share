# Step 5 · Alpha158 扩散数据增强

用预测日的 Alpha158 因子向量预测未来 5 日后复权累计对数收益。每个组同时训练 **LightGBM** 和 **MLP** 两个截面预测器。A/B/C/D 四组分别用真实样本、普通高斯扰动、无标签条件的扩散扰动、固定标签的条件扩散扰动。验证和测试均使用真实样本。

## 实验结果与权重

- [实验报告](report.md) 记录数据切分、增强方法、去噪器和统计检验。使用 [每日 Rank IC](results/report_test/daily_rank_ic.parquet) 和报告附录即可复算主检验，无需原始行情或 GPU。
- [全量验证结果](results/report_validation/summary.json) 和 [全量测试结果](results/report_test/summary.json) 来自冻结权重后的全截面评估。原训练用每天 256 只股票的验证样本选模。下文新训练命令默认以全截面选模，可能得到不同权重。
- [checkpoints/](checkpoints/) 按 A 至 D 组分为 `real`、`gaussian`、`diffusion`、`label_diffusion`。每组有 `lightgbm/predictor.txt`、`mlp/predictor.pt` 和训练记录。C、D 组另有 `denoiser.pt`。PyTorch 文件保存模型参数，可用 `torch.load(path, map_location="cpu", weights_only=True)` 读取。

仓库不含原始行情、因子面板、逐股票预测和云端 ZIP。重新训练时需自备同口径的后复权行情。使用 Git 克隆的项目时，将行情放在仓库根目录的 `data/` 下，进入 `05_alpha158_augmentation/` 后从下文第 2 步开始。

## 云端运行（Linux / JupyterLab Terminal）

### 1. 上传并解压

上传 `alpha158_cross_section_cloud_v2.zip` 到云实例的持久化目录。下面沿用之前的 `~/shared-nvme`。如果实例挂载目录不同，请在解压和重新连接的命令中使用实际路径。ZIP 已包含行情 Parquet，完整因子面板约 9 GB，准备时还会生成临时 Qlib 文件，建议预留至少 15 GB 可用空间。

```bash
cd "$HOME/shared-nvme"
unzip alpha158_cross_section_cloud_v2.zip -d alpha158_cross_section
cd alpha158_cross_section/05_alpha158_augmentation
ls -lh ../data/ashare_daily_2015_2025.parquet
df -h .
```

### 2. 检查 GPU 和 Python

使用实例镜像自带、已能访问 CUDA 的 Python。若当前 Conda 环境的 Python 找不到 PyTorch，把 `PY` 改为之前能导入 CUDA 版 PyTorch 的解释器完整路径，再重复检查。确认打印了 GPU 型号和 CUDA 张量求和结果后再开始训练。

```bash
nvidia-smi
PY="$(command -v python3)"
"$PY" -c 'import sys, torch; print(sys.executable, torch.__version__); assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0)); print(torch.ones(4, device="cuda").sum().item())'
"$PY" -m pip install -r <(sed '/^torch[<=>]/d' requirements.txt)
"$PY" -c 'import qlib, lightgbm, pyarrow; print("Qlib", qlib.__version__, "LightGBM", lightgbm.__version__, "PyArrow", pyarrow.__version__)'
```

依赖安装命令复用镜像里已通过检查的 CUDA 版 PyTorch。LightGBM 使用 CPU，MLP 和数据增强使用 GPU。

### 3. 后台跑完四组并生成报告

在上一步相同的目录和终端直接粘贴。下面按固定默认参数评估。数据准备运行一次，A/B/C/D 在一张 GPU 上顺序运行，每组训练 LightGBM 和 MLP。命令会创建新的结果目录，写入日志、进程号和退出码。关闭浏览器后，保持云实例运行即可继续计算。

```bash
mkdir -p ../runs
RUN_DIR="$(mktemp -d "$PWD/../runs/cloud_alpha158.XXXXXXXX")"
printf '%s\n' "$RUN_DIR" > ../runs/latest_cloud_run.txt

nohup bash -c '
  set -euo pipefail
  py="$1"
  out="$2"
  finish() {
    status=$?
    printf "%s\n" "$status" > "$out/exit_code"
  }
  trap finish EXIT

  "$py" -u 00_prepare.py --out "$out/data" --eval-per-day 0

  args=(--data "$out/data" --device cuda --train-windows 0 --models lightgbm mlp --test)
  "$py" -u 01_real.py            "${args[@]}" --out "$out/real"
  "$py" -u 02_gaussian.py        "${args[@]}" --out "$out/gaussian"
  "$py" -u 03_diffusion.py       "${args[@]}" --out "$out/diffusion"
  "$py" -u 04_label_diffusion.py "${args[@]}" --out "$out/label_diffusion"

  "$py" -u 05_report.py --data "$out/data" --runs "$out" --split validation
  "$py" -u 05_report.py --data "$out/data" --runs "$out" --split test
' alpha158 "$PY" "$RUN_DIR" </dev/null > "$RUN_DIR/run.log" 2>&1 &

printf '%s\n' "$!" > "$RUN_DIR/run.pid"
printf 'Run directory: %s\n' "$RUN_DIR"
tail -f "$RUN_DIR/run.log"
```

- Ctrl+C 只退出当前的 `tail` 日志查看。
- 正式运行使用全部训练窗口（`--train-windows 0`）和每个验证日、测试日的所有合格股票（`--eval-per-day 0`）。旧版 v2 压缩包中的准备脚本默认每天抽取至多 256 只，使用旧版时也请显式传入 0。已经生成的抽样面板需要重新准备才会生效。
- 若要反复调参，先从四组公共参数中去掉 `--test`，同时去掉最后一条测试报告命令。用 2023 年验证报告确定配置，再保留 `--test` 跑正式结果。

### 4. 查看进度和下载结果

重新连接后可以用下面的命令找到最新一次任务。退出码 0 表示两个报告都已生成。非零时查看日志末尾定位停在哪一步。

```bash
cd "$HOME/shared-nvme/alpha158_cross_section/05_alpha158_augmentation"
RUN_DIR="$(cat ../runs/latest_cloud_run.txt)"
tail -n 60 "$RUN_DIR/run.log"
if [ -f "$RUN_DIR/exit_code" ]; then
  cat "$RUN_DIR/exit_code"
else
  ps -p "$(cat "$RUN_DIR/run.pid")" -o pid,etime,stat,args
fi
```

- `report_test/summary.json` 包含正式样本外的平均 Rank IC、分年结果和组间置信区间。`report_test/daily_rank_ic.parquet` 包含每日明细。
- `report_validation/` 是验证报告。四组目录包含模型权重、训练记录和预测文件。
- 只需下载对照结果时，可在任务完成后把两份报告和日志压缩成一个小包。完整模型可从各组目录另行下载。

```bash
test "$(cat "$RUN_DIR/exit_code")" = 0 &&
  tar -czf "$RUN_DIR/reports.tar.gz" -C "$RUN_DIR" report_validation report_test run.log exit_code
```

## 用现有权重做全截面评估

`06_score_saved.py` 用于复评自己保存的完整训练输出。请在本目录运行，`--runs` 指向包含四组原始权重和各模型 `validation.npz` 的目录。公开的 `checkpoints/` 未包含这些逐股票验证文件，无法单独用于该脚本的复现核对。已准备好全量面板时跳过第一行。旧版 v2 压缩包没有这一评估脚本。

```bash
python 00_prepare.py --out ../runs/data_full --eval-per-day 0
python 06_score_saved.py --data ../runs/data_full --runs ../runs --device cuda --tf32
```

两种预测器均沿用原验证集选出的权重。脚本检查原验证样本的键、标签和预测，随后评估完整测试集。若原先按抽样验证集选模，补算全量验证分数不会改变当时的选模结果。CPU 推理可改用 `--device cpu` 并去掉 `--tf32`。输出默认放在 `--runs` 下的 `full_cross_section/`，包含复核记录、各组预测以及分验证集和测试集的报告。可用 `--out` 指定新目录。

## 数据与特征

- 默认读取项目 data/ 下的 ashare_daily_2015_2025.parquet。本机 G:/ashare_daily 的同名文件也可自动找到。可用 --source 指定路径。源 Parquet 需带 HFQ 价格元数据。
- 使用按代码类别划分的沪深普通 A 股，含创业板、科创板。每个截面纳入截至当日连续 60 个交易日和未来 5 个交易日收盘价、成交量均有效且为正的全部股票。未来有效性用于事后确定可评估样本，实盘当天无法预知。先逐日计算截面 Spearman Rank IC，再按日期等权平均。
- 用 `pyqlib 0.9.7` 直接计算 [Qlib Alpha158 默认公式](https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py#L57)。现有行情可计算 **157 列**，包括 9 个 K 线字段、3 个当日价格比值和 145 个滚动因子。若输入提供与 OHLC 同口径的后复权 `vwap` 列，则连同 `VWAP0` 计算全部 158 列。仅跑子集时可用 `--factors KLEN ROC20 RANK60` 等因子名。
- 缩尾和标准化参数从训练段固定种子抽取最多 25 万条真实行情估计。LightGBM 使用原生缺失值处理。MLP 和去噪器使用因子值与缺失掩码。标签完整落在各自区间内。默认 2015–2022 年训练、2023 年验证、2024–2025 年测试。

## 实验设置

准备完成后，四组可并行执行。四组使用同一份数据和相同命令参数，每组默认抽取同样的 25,000 个训练窗口。C 和 D 的去噪器从截至预测日的 60 日因子窗口学习并生成局部变体，C 的标签条件固定为零，D 输入标准化且截断的真实训练标签。下游预测器取合成窗口最后一天。B 在预测日因子上直接施加高斯扰动。B/C/D 使用同一批来源样本，保留原标签和缺失位置，并将预测日的扰动 RMS 对齐到 0.15 个标准化因子单位。A 在对应位置重复原样本，匹配预测器训练行数。每组只生成一次增强数据，两种预测器共享这张表。

MLP 默认训练 5 个 epoch。LightGBM 在 CPU 上训练，最多 300 棵树，每 25 棵评估一次。两者都按 2023 年的平均每日 Rank IC 选择权重。`--device` 控制 MLP 和数据增强使用的设备。`--models lightgbm` 或 `--models mlp` 可以只运行一种预测器，汇总时使用相同参数。

每组下的 `lightgbm/` 和 `mlp/` 保存模型、训练记录和预测。报告校验数据、参数和评估样本一致，给出 8 个结果的每日及分年 Rank IC、各预测器内的增强组配对差值、相同增强组内的模型差值，以及 20 个交易日分块 bootstrap 区间。

默认产物在项目根目录的 `runs/05_alpha158_augmentation/` 下。重跑时用 `--out` 新目录。完整因子面板约需 9 GB 磁盘空间，可通过 `--feature-batch-stocks` 调整特征计算内存。准备时用 `--max-stocks 24 --eval-per-day 14` 做 CPU 冒烟，再给四组加 `--device cpu --train-windows 96 --min-ic-stocks 5 --epochs 1 --diffusion-epochs 1 --width 8 --sample-steps 3 --trees 8 --tree-check-every 4 --lgb-min-leaf 8 --batch-size 16`。正式报告可以用 `--eval-per-day 0` 评估全部合格股票，并用多个共同种子复跑。
