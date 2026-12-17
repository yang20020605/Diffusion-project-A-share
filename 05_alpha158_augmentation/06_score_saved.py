"""Score frozen cross-sectional predictors on all eligible validation and test rows."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import torch

from common import DATA, GROUPS, MODELS, RUNS, Dataset, positive, publish_directory, write_json
from tabular import MLPRegressor


def load_predictor(folder, model, config, n_features, device):
    if model == "lightgbm":
        booster = lgb.Booster(model_file=str(folder / "predictor.txt"))
        selected = json.loads((folder / "training.json").read_text(encoding="utf-8"))["selected_trees"]
        if booster.current_iteration() != selected or booster.num_feature() != n_features:
            raise ValueError(f"Unexpected LightGBM checkpoint in {folder}")
        return lambda x: booster.predict(x, num_threads=config["lgb_threads"])
    mlp = MLPRegressor(n_features, config["width"])
    mlp.load_state_dict(torch.load(folder / "predictor.pt", map_location="cpu", weights_only=True))
    mlp.to(device).eval()

    @torch.inference_mode()
    def predict(x):
        features = torch.as_tensor(x, device=device)
        return torch.cat([mlp(batch) for batch in features.split(config["batch_size"])]).cpu().numpy()
    return predict


def check_reference(folder, keys, y, prediction, stock_count, model):
    """Compare the saved validation subset with its rows in the full cross-section."""
    def ids(k):
        return k[:, 0].astype(np.int64) * stock_count + k[:, 1]
    with np.load(folder / "validation.npz", allow_pickle=False) as ref:
        idx = np.searchsorted(ids(keys), ids(ref["keys"]))
        if (np.any(idx >= len(y)) or not np.array_equal(keys[idx], ref["keys"])
                or not np.array_equal(y[idx], ref["y"])):
            raise ValueError(f"Validation sample or labels differ in {folder}")
        expected = ref["prediction"].astype(np.float64)
        actual = prediction[idx]
    error = np.abs(actual - expected)
    corr = np.corrcoef(actual, expected)[0, 1]
    # CUDA and CPU matrix multiplication may use different floating point precision.
    if not (corr > 0.999999 and error.mean() < 1e-4 and error.max() < 0.005):
        raise ValueError(f"Cannot reproduce validation scores in {folder}: {corr=}, MAE={error.mean()}")
    if model == "lightgbm" and not np.allclose(actual, expected, atol=1e-10, rtol=1e-10):
        raise ValueError(f"Tree scores differ in {folder}")
    return {"rows": len(idx), "correlation": float(corr), "max_abs_error": float(error.max()),
            "mean_abs_error": float(error.mean()), "exact": bool(np.array_equal(actual, expected))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--tf32", action="store_true", help="Use TF32 for CUDA MLP inference.")
    parser.add_argument("--bootstrap", type=positive, default=10000)
    args = parser.parse_args()
    output = args.out or args.runs / "full_cross_section"
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = args.tf32
    elif args.tf32:
        parser.error("--tf32 requires --device cuda")
    data = Dataset(args.data)
    if data.meta["eval_per_day"] or data.meta["eligible_windows"] != data.meta["prepared_windows"]:
        raise ValueError("Run 00_prepare.py with --eval-per-day 0 first.")
    predictors, checks = {}, {}
    source_id = None
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix=".score-") as temp:
        stage = Path(temp) / "full"
        stage.mkdir()
        for group in GROUPS:
            run = args.runs / group
            cfg = json.loads((run / "run.json").read_text(encoding="utf-8"))
            if source_id is None:
                source_id = cfg["dataset_id"]
            if (cfg["dataset_id"] != source_id or cfg["group"] != group
                    or cfg["predictor_input"] != "prediction_date"):
                raise ValueError(f"Incompatible run: {group}")
            if not cfg["train_windows"] and cfg["train_observations"] != len(data.split("train")[1]):
                raise ValueError("Training window count changed.")
            for model in MODELS:
                (stage / group / model).mkdir(parents=True)
                predictors[group, model] = load_predictor(run / model, model, cfg, data.features.shape[-1], args.device)
            # Record both IDs. Never relabel the training artifacts or the rebuilt dataset.
            write_json(stage / group / "run.json", {
                **cfg, "training_dataset_id": source_id, "dataset_id": data.meta["id"],
                "frozen_inference": True, "test": True, "inference_device": args.device, "tf32": args.tf32,
            })
        for split in ("validation", "test"):
            keys, y = data.split(split)
            if len(y) != data.meta["eligible_windows"][split]:
                raise ValueError(f"Missing {split} rows.")
            # Read the memory-mapped panel in stock order. Restore day order before computing IC.
            order = np.argsort(keys[:, 1], kind="stable")
            scores = {pair: np.empty(len(y), dtype=np.float64) for pair in predictors}
            for start in range(0, len(y), 131072):
                pos = order[start:start + 131072]
                x = data.snapshots(keys[pos])
                for pair, predict in predictors.items():
                    scores[pair][pos] = predict(x)
                print(split, start + len(pos), "/", len(y), flush=True)
            for (group, model), pred in scores.items():
                if not np.isfinite(pred).all():
                    raise ValueError(f"Non-finite predictions for {group}/{model}")
                if split == "validation":
                    checks[f"{group}/{model}"] = check_reference(
                        args.runs / group / model, keys, y, pred, data.meta["stocks"], model)
                np.savez_compressed(stage / group / model / f"{split}.npz", keys=keys, y=y, prediction=pred)
            subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("05_report.py")),
                            "--data", str(args.data), "--runs", str(stage), "--split", split,
                            "--bootstrap", str(args.bootstrap)], check=True)
        write_json(stage / "reproduction.json", {
            "training_dataset_id": source_id, "evaluation_dataset_id": data.meta["id"],
            "device": args.device, "tf32": args.tf32, "validation_checks": checks,
        })
        publish_directory(stage, output)
    print(output)


if __name__ == "__main__":
    main()
