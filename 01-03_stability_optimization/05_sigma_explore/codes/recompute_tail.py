"""Offline tail-metric recomputation from saved return paths.

Never loads a checkpoint and never samples: reads only *.npz files, so the
evaluation criterion is independent of the alpha floor that produced the data.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from market_data import RUNS, save_json, tail_summary

from market_data import TAIL_SIGMA_LEVELS, TAIL_ABS_RETURN_LEVELS
TAIL_KEYS = (("samples", "nonfinite_rate", "quantiles")
             + tuple(f"outside_{s}_train_sigma_rate" for s in TAIL_SIGMA_LEVELS)
             + tuple(f"outside_abs_{n}_rate" for n in TAIL_ABS_RETURN_LEVELS))


def load_stats(training_json):
    cfg = json.loads(Path(training_json).read_text(encoding="utf-8"))["config"]
    return cfg["mean"][0], cfg["scale"][0]


def recompute_rollout(source, mean, scale, out):
    source, out = Path(source), Path(out)
    summary = json.loads((source / "rollout_summary.json").read_text(encoding="utf-8"))
    series = np.load(source / "rollout_paths.npz")
    for days_key, block in summary["horizons"].items():
        days = int(days_key)
        for label, metrics in block.items():
            if label not in series:
                continue
            values = series[label][..., :days]
            for key in TAIL_KEYS:
                metrics.pop(key, None)
            metrics["daily_tail"] = tail_summary(values, mean, scale)
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "rollout_summary_multitail.json", summary)
    print(f"Rollout tail metrics -> {out / 'rollout_summary_multitail.json'}")


def recompute_one_day(source, mean, scale, out, name):
    source, out = Path(source), Path(out)
    result = json.loads((source / "one_day.json").read_text(encoding="utf-8"))
    returns = np.load(source / "one_day_samples.npz")
    for label in ("real", "ddpm", "flow"):
        if label in returns and label in result:
            values = returns[label]
            for key in TAIL_KEYS:
                result[label].pop(key, None)
            result[label].update(tail_summary(values, mean, scale))
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / f"one_day_{name}_multitail.json", result)
    print(f"One-day tail metrics -> {out / f'one_day_{name}_multitail.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=RUNS / "01_ddpm" / "training.json")
    parser.add_argument("--rollout", type=Path, default=RUNS / "03_rollout")
    parser.add_argument("--ddpm-one-day", type=Path, default=RUNS / "01_ddpm")
    parser.add_argument("--flow-one-day", type=Path, default=RUNS / "02_flow")
    parser.add_argument("--out", type=Path, default=RUNS / "05_tail_recheck")
    args = parser.parse_args()

    mean, scale = load_stats(args.training)
    recompute_rollout(args.rollout, mean, scale, args.out)
    recompute_one_day(args.ddpm_one_day, mean, scale, args.out, "ddpm")
    recompute_one_day(args.flow_one_day, mean, scale, args.out, "flow")
    print(f"Done. Original files untouched; results in {args.out}")


if __name__ == "__main__":
    main()
