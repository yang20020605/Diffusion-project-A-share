测试评价口径
数据来自ᾱ下界=0.03条件下的运行结果，即“codes/runs”。

在 codes 目录下打开 cmd，确认环境已装 numpy，然后运行：

python recompute_tail.py --training runs/01_ddpm/training.json --rollout runs/03_rollout --ddpm-one-day runs/01_ddpm --flow-one-day runs/02_flow --out runs/05_tail_recheck

运行前确认 runs/05_tail_recheck 目录不存在。若上次已跑过，先删掉该目录，或把 --out 换成新目录名。

预期输出：

Rollout tail metrics -> runs\05_tail_recheck\rollout_summary_multitail.json
One-day tail metrics -> runs\05_tail_recheck\one_day_ddpm_multitail.json
One-day tail metrics -> runs\05_tail_recheck\one_day_flow_multitail.json
Done. Original files untouched; results in runs\05_tail_recheck

原始 json 不会被修改，新结果单独写在 runs/05_tail_recheck/。