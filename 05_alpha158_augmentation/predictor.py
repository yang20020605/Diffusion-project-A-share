"""Fit cross-sectional LightGBM and MLP on a shared augmentation arm."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from common import DATA, MODELS, RUNS, Dataset, positive, publish_directory, write_json
from diffusion import edit, fit_denoiser, match_rms, noise_like
from tabular import fit_lightgbm, fit_mlp

FITTERS = {"lightgbm": fit_lightgbm, "mlp": fit_mlp}

def args_for(group):
    parser = argparse.ArgumentParser(description=f"Alpha158 experiment arm: {group}")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=RUNS / group)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-windows", type=int, default=25000, help="0 uses all eligible training windows.")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--epochs", type=positive, default=5, help="MLP training epochs.")
    parser.add_argument("--batch-size", type=positive, default=128)
    parser.add_argument("--width", type=positive, default=48)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--trees", type=positive, default=300, help="Maximum LightGBM boosting rounds.")
    parser.add_argument("--tree-check-every", type=positive, default=25)
    parser.add_argument("--lgb-lr", type=float, default=0.03)
    parser.add_argument("--lgb-leaves", type=positive, default=31)
    parser.add_argument("--lgb-min-leaf", type=positive, default=32)
    parser.add_argument("--lgb-threads", type=positive, default=4)
    parser.add_argument("--augment-ratio", type=float, default=0.5, help="Number of donors per real training window.")
    parser.add_argument("--strength", type=float, default=0.15, help="Perturbation RMS in standardized factor units.")
    parser.add_argument("--diffusion-epochs", type=positive, default=4)
    parser.add_argument("--noise-step", type=positive, default=200)
    parser.add_argument("--sample-steps", type=positive, default=12)
    parser.add_argument("--min-ic-stocks", type=positive, default=20)
    parser.add_argument("--test", action="store_true", help="Score the untouched test split after validation selects checkpoints.")
    args = parser.parse_args()
    if args.seed < 0 or args.train_windows < 0 or args.width % 4:
        parser.error("Use a nonnegative seed and window cap, and a width divisible by four.")
    if not (0 < args.augment_ratio <= 1 and np.isfinite(args.strength) and args.strength > 0
            and np.isfinite(args.lr) and args.lr > 0):
        parser.error("Require 0 < augment-ratio <= 1, positive finite strength and learning rate.")
    if not args.sample_steps <= args.noise_step <= 1000 or args.min_ic_stocks < 3:
        parser.error("Require sample-steps <= noise-step <= 1000 and min-ic-stocks >= 3.")
    if len(set(args.models)) != len(args.models):
        parser.error("Each predictor may only be requested once.")
    if not np.isfinite(args.lgb_lr) or args.lgb_lr <= 0 or args.lgb_leaves < 2:
        parser.error("Require positive finite LightGBM learning rate and at least two leaves.")
    return args


def select_device(requested):
    available = torch.cuda.is_available()
    if requested == "cuda" and not available:
        raise RuntimeError("This Python environment cannot access CUDA.")
    name = "cuda" if requested == "cuda" or (requested == "auto" and available) else "cpu"
    if name == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return torch.device(name)


def build_augmentation(group, data, keys, condition, donors, args, device, out, augmented):
    rng = torch.Generator(device=device).manual_seed(args.seed + 9)
    model, schedule = None, None
    if group in {"diffusion", "label_diffusion"}:
        model, schedule, history = fit_denoiser(data, keys, condition, args, device, rng)
        torch.save(model.state_dict(), out / "denoiser.pt")
        write_json(out / "diffusion_training.json", {"noise_loss": history})

    rms = []
    for start in range(0, len(donors), args.batch_size):
        ids = donors[start:start + args.batch_size]
        if model is None:
            sample = torch.as_tensor(data.snapshots(keys[ids]), device=device).unsqueeze(1)
        else:
            sample = torch.as_tensor(data.inputs(keys[ids]), device=device)
        observed = torch.isfinite(sample)
        sample = sample.masked_fill(~observed, 0)
        if model is None:
            delta = noise_like(sample, rng)
        else:
            labels = torch.as_tensor(condition[ids], device=device)
            delta = edit(model, schedule, sample, observed, labels, args, rng) - sample
        # Match the perturbation on the date both downstream models actually see.
        current, mask = sample[:, -1:], observed[:, -1:]
        delta = match_rms(delta[:, -1:], mask, args.strength)
        after = (current + delta).masked_fill(~mask, torch.nan)
        if (mask & ~torch.isfinite(after)).any():
            raise FloatingPointError("Non-finite values at observed positions after augmentation.")
        augmented[start:start + len(ids)] = after[:, 0].cpu().numpy()
        rms.extend((delta.square().sum((1, 2)) / mask.sum((1, 2)).clamp(min=1)).sqrt().tolist())
    write_json(out / "augmentation.json", {"count": len(donors), "rms_scope": "prediction_date",
                                           "rms_quantiles": np.quantile(rms, [0, 0.5, 1]).tolist()})


def train_arm(group):
    args = args_for(group)
    if args.out.exists():
        raise FileExistsError(args.out)
    device = select_device(args.device)
    data = Dataset(args.data)
    train_keys, train_y = data.split("train")
    if args.train_windows and args.train_windows < len(train_y):
        subset = np.random.default_rng(data.meta["data_seed"]).choice(len(train_y), args.train_windows, replace=False)
        train_keys, train_y = train_keys[subset], train_y[subset]
    val_keys, val_y = data.split("validation")
    count = len(train_y)
    donors = np.random.default_rng(args.seed + 1).choice(count, max(1, round(count * args.augment_ratio)), replace=False)
    mean, std = float(train_y.mean()), float(train_y.std())
    if std <= 0 or not np.isfinite(std):
        raise ValueError("Training labels must have finite nonzero variance.")
    target = (train_y - mean) / std
    condition = np.clip(target, -5, 5) if group == "label_diffusion" else np.zeros_like(target)
    y = np.r_[target, target[donors]]
    val_x = data.snapshots(val_keys)
    if args.test:
        test_keys, test_y = data.split("test")
        test_x = data.snapshots(test_keys)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".experiment-") as temp:
        out = Path(temp) / "result"
        out.mkdir()
        x = np.empty((len(y), data.features.shape[-1]), dtype=np.float32)
        for start in range(0, count, 8192):
            x[start:min(start + 8192, count)] = data.snapshots(train_keys[start:start + 8192])
        if group == "real":
            x[count:] = x[donors]
        else:
            build_augmentation(group, data, train_keys, condition, donors, args, device, out, x[count:])

        for name in args.models:
            model_dir = out / name
            model_dir.mkdir()
            predict, val_prediction, details = FITTERS[name](x, y, (val_x, val_keys, val_y), args, device, model_dir)
            np.savez_compressed(model_dir / "validation.npz", keys=val_keys, y=val_y, prediction=val_prediction)
            if args.test:
                estimate = predict(test_x)
                if not np.isfinite(estimate).all():
                    raise FloatingPointError(f"Non-finite {name} test predictions.")
                np.savez_compressed(model_dir / "test.npz", keys=test_keys, y=test_y, prediction=estimate)
            write_json(model_dir / "training.json", details)
            del predict
        write_json(out / "run.json", {
            **{key: val for key, val in vars(args).items() if key not in {"data", "out", "device"}},
            "device": str(device), "dataset_id": data.meta["id"], "group": group, "train_observations": count,
            "donors": len(donors), "predictor_rows": len(y), "predictor_input": "prediction_date",
            "return_center": mean, "return_std": std,
        })
        publish_directory(out, args.out)
    print(args.out)
