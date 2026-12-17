"""Compare matched daily Rank IC and bootstrap paired differences by date."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common import DATA, GROUPS, MODELS, RUNS, Dataset, average_ic, daily_ic, positive, publish_directory, write_json

PAIRS = (("gaussian", "real"), ("diffusion", "gaussian"), ("label_diffusion", "real"),
         ("label_diffusion", "gaussian"), ("label_diffusion", "diffusion"))


def paired_ci(values, block, repetitions, rng):
    n = len(values)
    if n < 2 * block:
        return None
    blocks = rng.integers(n - block + 1, size=(repetitions, (n + block - 1) // block))
    index = (blocks[..., None] + np.arange(block)).reshape(repetitions, -1)[:, :n]
    return np.quantile(values[index].mean(axis=1), (0.025, 0.975)).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--block-days", type=positive, default=20)
    parser.add_argument("--bootstrap", type=positive, default=2000)
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("Each predictor may only be requested once.")
    output = args.out or args.runs / f"report_{args.split}"
    if output.exists():
        raise FileExistsError(output)
    data = Dataset(args.data)
    keys, y = data.split(args.split)
    configs, ic = {}, {model: {} for model in args.models}
    agreed = ("seed", "train_windows", "train_observations", "donors", "epochs", "batch_size", "width", "lr",
              "augment_ratio", "strength", "predictor_rows", "predictor_input", "diffusion_epochs",
              "noise_step", "sample_steps", "min_ic_stocks", "device", "trees", "tree_check_every",
              "lgb_lr", "lgb_leaves", "lgb_min_leaf", "lgb_threads")
    for group in GROUPS:
        run = args.runs / group
        cfg = json.loads((run / "run.json").read_text(encoding="utf-8"))
        if cfg["group"] != group or cfg["dataset_id"] != data.meta["id"]:
            raise ValueError(f"{group} has a different dataset or incorrect group identifier.")
        configs[group] = {key: cfg[key] for key in agreed}
        if configs[group] != configs["real"]:
            fields = [key for key in agreed if configs[group][key] != configs["real"][key]]
            raise ValueError(f"{group} has unmatched settings: {', '.join(fields)}.")
        for model in args.models:
            if model not in cfg["models"]:
                raise ValueError(f"{group} has no {model} result. Run that arm with --models {model}.")
            prediction_file = run / model / f"{args.split}.npz"
            with np.load(prediction_file, allow_pickle=False) as result:
                if not np.array_equal(result["keys"], keys) or not np.array_equal(result["y"], y):
                    raise ValueError(f"{group}/{model} has mismatched evaluation windows or labels.")
                days, ic[model][group], sizes = daily_ic(keys, y, result["prediction"], cfg["min_ic_stocks"])

    common = np.logical_and.reduce([np.isfinite(values) for groups in ic.values() for values in groups.values()])
    if not common.any():
        raise ValueError("No dates give a Rank IC for all requested predictors and arms.")
    dates = data.windows["dates"][days]
    year = dates.astype("datetime64[Y]").astype(str)
    rng = np.random.default_rng(187)
    def comparison(left, right):
        diff = left[common] - right[common]
        return {"mean_difference": float(diff.mean()),
                "block_bootstrap_95_ci": paired_ci(diff, args.block_days, args.bootstrap, rng)}

    years = np.unique(year[common])
    models = {}
    daily = {}
    for model, groups in ic.items():
        models[model] = {
            "rank_ic": {
                group: {"mean_rank_ic": average_ic(values[common]),
                        "yearly_mean_rank_ic": {key: average_ic(values[common & (year == key)]) for key in years}}
                for group, values in groups.items()
            },
            "augmentation_comparisons": {
                f"{left}_minus_{right}": comparison(groups[left], groups[right]) for left, right in PAIRS
            },
        }
        daily.update({f"{model}_{group}": values for group, values in groups.items()})
    predictor_comparisons = {}
    if "mlp" in ic and "lightgbm" in ic:
        predictor_comparisons = {
            f"mlp_minus_lightgbm_{group}": comparison(ic["mlp"][group], ic["lightgbm"][group])
            for group in GROUPS
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".report-") as temp:
        stage = Path(temp) / "report"
        stage.mkdir()
        write_json(stage / "summary.json", {
            "split": args.split, "feature_set": data.meta["feature_set"], "feature_count": data.features.shape[-1],
            "days": int(common.sum()), "observed_stocks": len(y),
            "unmatched_ic_dates": int((~common).sum()), "block_days": args.block_days,
            "bootstrap": args.bootstrap, "settings": configs["real"], "models": models,
            "predictor_comparisons": predictor_comparisons,
        })
        pq.write_table(pa.table({"date": pa.array(dates), "stocks": sizes, "common": common, **daily}),
                       stage / "daily_rank_ic.parquet", compression="zstd")
        publish_directory(stage, output)
    print(output)


if __name__ == "__main__":
    main()
