"""Cross-sectional regressors fitted on one factor row per stock and date."""
import lightgbm as lgb
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import average_ic, daily_ic


class MLPRegressor(nn.Module):
    def __init__(self, factors, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * factors, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, features):
        observed = torch.isfinite(features)
        values = features.masked_fill(~observed, 0)
        return self.net(torch.cat((values, observed.to(values.dtype)), dim=-1)).squeeze(-1)


def validation_score(keys, y, prediction, min_stocks):
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Non-finite predictor output.")
    return average_ic(daily_ic(keys, y, prediction, min_stocks)[1])


def fit_mlp(x, y, validation, args, device, output):
    torch.manual_seed(args.seed)
    model = MLPRegressor(x.shape[1], args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed + 2)
    val_x, val_keys, val_y = validation
    checkpoint = output / "predictor.pt"
    history, best = [], -np.inf
    selected_epoch, best_prediction = None, None

    @torch.inference_mode()
    def predict(values):
        model.eval()
        return np.concatenate([
            model(torch.as_tensor(values[i:i + args.batch_size], device=device)).cpu().numpy()
            for i in range(0, len(values), args.batch_size)
        ])

    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(y))
        model.train()
        total = 0.0
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            predicted = model(torch.as_tensor(x[idx], device=device))
            target = torch.as_tensor(y[idx], device=device)
            loss = F.smooth_l1_loss(predicted, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite MLP loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)

        val_prediction = predict(val_x)
        score = validation_score(val_keys, val_y, val_prediction, args.min_ic_stocks)
        history.append({"epoch": epoch, "training_loss": total / len(y), "validation_rank_ic": score})
        print(f"MLP epoch {epoch}/{args.epochs}, validation Rank IC {score}", flush=True)
        if score is not None and score > best:
            best, selected_epoch, best_prediction = score, epoch, val_prediction
            torch.save(model.state_dict(), checkpoint)
    if selected_epoch is None:
        raise ValueError("No MLP epoch gave a measurable validation Rank IC.")
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return predict, best_prediction, {
        "selected_epoch": selected_epoch, "best_validation_rank_ic": best, "history": history,
        "optimizer_updates": args.epochs * ((len(y) + args.batch_size - 1) // args.batch_size),
    }


def fit_lightgbm(x, y, validation, args, device, output):
    del device  # LightGBM uses CPU to keep the benchmark portable.
    val_x, val_keys, val_y = validation
    training = lgb.Dataset(x, label=y, free_raw_data=False)
    booster = lgb.train(
        {"objective": "regression", "learning_rate": args.lgb_lr, "num_leaves": args.lgb_leaves,
         "min_data_in_leaf": args.lgb_min_leaf, "num_threads": args.lgb_threads,
         "seed": args.seed, "deterministic": True, "force_col_wise": True, "verbosity": -1},
        training, num_boost_round=args.trees,
    )
    available = booster.current_iteration()
    rounds = list(range(args.tree_check_every, available, args.tree_check_every)) + [available]
    history, best = [], -np.inf
    selected_round, best_prediction = None, None
    for iteration in rounds:
        val_prediction = booster.predict(val_x, num_iteration=iteration, num_threads=args.lgb_threads)
        score = validation_score(val_keys, val_y, val_prediction, args.min_ic_stocks)
        history.append({"trees": iteration, "validation_rank_ic": score})
        print(f"LightGBM trees {iteration}/{args.trees}, validation Rank IC {score}", flush=True)
        if score is not None and score > best:
            best, selected_round, best_prediction = score, iteration, val_prediction
    if selected_round is None:
        raise ValueError("No LightGBM checkpoint gave a measurable validation Rank IC.")
    booster.save_model(str(output / "predictor.txt"), num_iteration=selected_round)

    def predict(values):
        return booster.predict(values, num_iteration=selected_round, num_threads=args.lgb_threads)

    return predict, best_prediction, {
        "trees_trained": available, "selected_trees": selected_round, "best_validation_rank_ic": best, "history": history,
    }
