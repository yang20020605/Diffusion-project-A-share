"""Shared conditional generator for DDPM, rectified flow, and hybrid OHLC."""
import argparse
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from market_data import PANEL, choose_windows, date_splits, load_panel, price_band_summary, save_json, tail_summary, values_at, window_indices


class HistoryDataset(Dataset):
    def __init__(self, values, indices, context, mean, scale):
        self.values = values
        self.indices = indices
        self.context = context
        self.mean = mean
        self.scale = scale

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        start, security = self.indices[index]
        stop = start + self.context
        history = (self.values[start:stop, security] - self.mean) / self.scale
        target = self.values[stop, security]
        state = 0 if len(target) == 1 else int(target[2] == 0) + 2 * int(target[3] == 0)
        return history, (target - self.mean) / self.scale, state


class Generator(nn.Module):
    def __init__(self, context, dimensions, width, kind):
        super().__init__()
        self.kind = kind
        self.dimensions = dimensions
        self.input = nn.Linear(dimensions, width)
        self.position = nn.Parameter(torch.randn(1, context, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, nhead=4, dim_feedforward=width * 2, dropout=0.0, batch_first=True, norm_first=True,
        )
        self.history_encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        mask = torch.ones((context, context), dtype=torch.bool).triu(1)
        self.register_buffer("causal_mask", mask, persistent=False)
        self.state_head = nn.Linear(width, 4) if kind == "hybrid" else None
        condition_dimensions = 4 if self.state_head is not None else 0
        self.head = nn.Sequential(
            nn.Linear(width + dimensions + 3 + condition_dimensions, width * 2),
            nn.SiLU(), nn.Linear(width * 2, width * 2),
            nn.SiLU(), nn.Linear(width * 2, dimensions),
        )

    def encode(self, history):
        tokens = self.input(history) + self.position
        return self.history_encoder(tokens, mask=self.causal_mask)[:, -1]

    def velocity(self, value, t, context, state=None):
        t = t.reshape(-1, 1)
        areas = [value, t, torch.sin(torch.pi * t), torch.cos(torch.pi * t), context]
        if self.state_head is not None:
            areas.append(F.one_hot(state, num_classes=4).to(value.dtype))
        return self.head(torch.cat(areas, dim=-1))


def alpha_bars(device, steps=1000, min_alpha_bar=0.01):
    time = torch.arange(steps + 1, dtype=torch.float64, device=device) / steps
    curve = torch.cos((time + 0.008) / 1.008 * torch.pi / 2).square()
    betas = (1 - curve[1:] / curve[:-1]).clamp(max=0.999)
    bars = torch.cat((curve.new_ones(1), (1 - betas).cumprod(0)))
    return bars.clamp_min(min_alpha_bar).float()


def shadow_mask(state):
    mask = torch.ones((len(state), 4), dtype=torch.bool, device=state.device)
    mask[:, 2] = (state % 2) == 0
    mask[:, 3] = (state // 2) == 0
    return mask


def objective(model, history, target, state, schedule, rng):
    context = model.encode(history)
    count = len(target)
    noise = torch.randn(target.shape, device=target.device, generator=rng)
    if model.kind == "ddpm":
        step = torch.randint(1, len(schedule), (count,), device=target.device, generator=rng)
        band = schedule[step, None]
        current = band.sqrt() * target + (1 - band).sqrt() * noise
        predicted = model.velocity(current, step / (len(schedule) - 1), context)
        return F.mse_loss(predicted, noise)

    t = torch.rand((count, 1), device=target.device, generator=rng)
    if model.state_head is not None:
        mask = shadow_mask(state)
        noise = torch.where(mask, noise, target)
    current = torch.lerp(noise, target, t)
    predicted = model.velocity(current, t, context, state)
    residual = (predicted - (target - noise)).square()
    if model.state_head is not None:
        return residual[mask].mean() + F.cross_entropy(model.state_head(context), state)
    return residual.mean()


def choose_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment.")
    device = torch.device("cuda" if name == "cuda" or (name == "auto" and torch.cuda.is_available()) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return device


def positive(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def add_evaluation_args(parser):
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-steps", type=positive, default=25)
    parser.add_argument("--test-windows", type=positive, default=128)
    parser.add_argument("--samples", type=positive, default=64)


def add_training_args(parser):
    add_evaluation_args(parser)
    parser.add_argument("--context", type=positive, default=60)
    parser.add_argument("--width", type=positive, default=32)
    parser.add_argument("--epochs", type=positive, default=5)
    parser.add_argument("--batch-size", type=positive, default=128)
    parser.add_argument("--train-windows", type=int, default=50000, help="0 uses every eligible window.")
    parser.add_argument("--val-windows", type=positive, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--price-tick", type=float, default=0.01, help="Quote rounding for the zero-return diagnostic.")
    parser.add_argument("--min-alpha-bar", type=float, default=0.01,
                    help="Cosine alpha-bar floor for DDPM.")


def get_splits(panel):
    return date_splits(panel["dates"], str(panel["train_end"]), str(panel["val_end"]), int(panel.get("embargo", 0)))


def epoch_loss(model, loader, schedule, rng, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for history, target, state in loader:
            history, target, state = (tensor.to(device) for tensor in (history, target, state))
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = objective(model, history, target, state, schedule, rng)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training or validation loss.")
            if training:
                loss.backward()
                optimizer.step()
            total += loss.detach().item() * len(target)
    return total / len(loader.dataset)


def fit(args, panel, out, kind, dimensions, device):
    if args.width % 4 or args.train_windows < 0 or not np.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Width must be divisible by 4, window cap nonnegative and learning rate positive.")
    if not (0.0 < args.min_alpha_bar < 1.0):
        raise ValueError("min_alpha_bar must lie strictly between 0 and 1.")
    torch.manual_seed(args.seed)
    values = panel["features"][..., :dimensions]
    splits = get_splits(panel)
    train_values = values[splits["train"]]
    mean = np.nanmean(train_values, axis=(0, 1), dtype=np.float64).astype(np.float32)
    scale = np.nanstd(train_values, axis=(0, 1), dtype=np.float64).astype(np.float32)
    if not np.isfinite(mean).all() or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Training features must have nonzero finite variance.")

    train = (choose_windows(values, splits["train"], args.context, 1, args.train_windows, args.seed)
             if args.train_windows else window_indices(values, splits["train"], args.context, 1))
    val = choose_windows(values, splits["validation"], args.context, 1, args.val_windows, args.seed + 1)
    loader_rng = torch.Generator().manual_seed(args.seed)
    training = DataLoader(HistoryDataset(values, train, args.context, mean, scale),
                          batch_size=args.batch_size, shuffle=True, generator=loader_rng)
    validation = DataLoader(HistoryDataset(values, val, args.context, mean, scale), batch_size=args.batch_size)
    model = Generator(args.context, dimensions, args.width, kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = alpha_bars(device, min_alpha_bar=args.min_alpha_bar) if kind == "ddpm" else None
    rng = torch.Generator(device=device).manual_seed(args.seed + 2)

    out.mkdir(parents=True, exist_ok=False)
    config = {
        "kind": kind, "dimensions": dimensions, "context": args.context, "width": args.width,
        "mean": mean.tolist(), "scale": scale.tolist(), "seed": args.seed,
        "train_end": str(panel["train_end"]), "val_end": str(panel["val_end"]),
        "train_windows": len(train), "validation_windows": len(val),
        "train_window_limit": args.train_windows, "validation_window_limit": args.val_windows,
        "batch_size": args.batch_size, "epochs": args.epochs, "lr": args.lr,
        "min_alpha_bar": args.min_alpha_bar if kind == "ddpm" else None,
    }
    best = np.inf
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss = epoch_loss(model, training, schedule, rng, device, optimizer)
        val_rng = torch.Generator(device=device).manual_seed(args.seed + 3)
        val_loss = epoch_loss(model, validation, schedule, val_rng, device)
        history.append({"epoch": epoch, "training_loss": train_loss, "validation_loss": val_loss})
        save_json(out / "training.json", {"config": config, "history": history})
        if val_loss < best:
            best = val_loss
            staging = out / "checkpoint.tmp"
            torch.save({"model": model.state_dict(), "config": config, "epoch": epoch}, staging)
            staging.replace(out / "checkpoint.pt")
        print(f"{kind} epoch {epoch}/{args.epochs}, train {train_loss:.5f}, validation {val_loss:.5f}", flush=True)
    return out / "checkpoint.pt"


class Sampler:
    def __init__(self, checkpoint, panel, device):
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        self.config = state["config"]
        for key in ("train_end", "val_end"):
            if self.config[key] != str(panel[key]):
                raise ValueError(f"Checkpoint and panel have different {key}.")
        cfg = self.config
        self.model = Generator(cfg["context"], cfg["dimensions"], cfg["width"], cfg["kind"]).to(device)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.mean = torch.tensor(cfg["mean"], device=device, dtype=torch.float32)
        self.scale = torch.tensor(cfg["scale"], device=device, dtype=torch.float32)
        self.schedule = alpha_bars(device, min_alpha_bar=cfg.get("min_alpha_bar", 0.01)) if cfg["kind"] == "ddpm" else None
        self.device = device

    @torch.inference_mode()
    def draw(self, histories, repeats, steps, seed, trace=False):
        if self.schedule is not None and steps > len(self.schedule) - 1:
            raise ValueError("DDIM sampling steps cannot exceed 1000.")
        rng = torch.Generator(device=self.device).manual_seed(seed)
        batches, trajectory = [], []
        block_size = max(1, 512 // repeats)
        for j in range(0, len(histories), block_size):
            h = torch.as_tensor(histories[j:j + block_size], device=self.device, dtype=torch.float32)
            h = (h - self.mean) / self.scale
            context = self.model.encode(h).repeat_interleave(repeats, dim=0)
            value = torch.randn((len(context), len(self.mean)), generator=rng, device=self.device)
            state, mask = None, None
            if self.model.state_head is not None:
                state = torch.multinomial(self.model.state_head(context).softmax(-1), 1, generator=rng).flatten()
                mask = shadow_mask(state)
                value = torch.where(mask, value, -self.mean / self.scale)

            if trace and j == 0:
                trajectory.append(value[:8, 0].cpu().numpy())
            total = (len(self.schedule) - 1) if self.schedule is not None else steps
            grid = [k * total // steps for k in range(steps + 1)]
            if self.schedule is not None:
                grid.reverse()

            for current, following in zip(grid, grid[1:]):
                t = value.new_full((len(value),), current / total)
                predicted = self.model.velocity(value, t, context, state)
                if self.schedule is not None:
                    alpha, next_alpha = self.schedule[current], self.schedule[following]
                    clean = (value - (1 - alpha).sqrt() * predicted) / alpha.sqrt()
                    value = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * predicted
                else:
                    if mask is not None:
                        predicted = torch.where(mask, predicted, 0)
                    value = value + predicted / steps
                if trace and j == 0:
                    trajectory.append(value[:8, 0].cpu().numpy())

            value = value * self.scale + self.mean
            if self.model.dimensions == 4:
                value[:, 2:] = value[:, 2:].abs()
            if mask is not None:
                value = torch.where(mask, value, 0)
            batches.append(value.reshape(len(h), repeats, -1).cpu().numpy())
        return np.concatenate(batches), np.asarray(trajectory)


def sample_panel(panel, models, limit, seed, horizon=1):
    contexts = {m.config["context"] for m in models}
    dimensions = {m.config["dimensions"] for m in models}
    if len(contexts) != 1 or len(dimensions) != 1:
        raise ValueError("Paired evaluation requires equal history length and feature dimension.")
    context = contexts.pop()
    values = panel["features"][..., :dimensions.pop()]
    indices = choose_windows(values, get_splits(panel)["test"], context, horizon, limit, seed)
    windows = values_at(values, indices, context + horizon)
    previous_close = panel["prev_close"][indices[:, 0] + context, indices[:, 1]]
    return indices, windows[:, :context], windows[:, context:], previous_close


def evaluate_one_day(panel, models, args, out):
    indices, history, target, prev = sample_panel(panel, models, args.test_windows, args.seed)
    mean, scale = models[0].config["mean"][0], models[0].config["scale"][0]
    results = {"test_contexts": len(history), "samples_per_context": args.samples, "sampling_steps": args.sample_steps,
               "seed": args.seed, "price_tick_for_diagnostic": args.price_tick}
    returns = {"real": target[:, 0, 0]}
    traces = {}
    results["real"] = {
        **tail_summary(returns["real"], mean, scale),
        "zero_by_price": price_band_summary(returns["real"], prev, args.price_tick),
    }
    for model in models:
        label = model.config["kind"]
        started = perf_counter()
        generated, traces[label] = model.draw(history, args.samples, args.sample_steps, args.seed + 10, trace=True)
        elapsed = perf_counter() - started
        returns[label] = generated[:, :, 0]
        results[label] = {
            **tail_summary(returns[label], mean, scale),
            "elapsed_seconds_including_encoding_and_transfer": elapsed,
            "zero_by_price": price_band_summary(returns[label], prev[:, None], args.price_tick),
        }
    save_json(out / "one_day.json", results)
    np.savez_compressed(out / "one_day_samples.npz", indices=indices, **returns)

    low, high = np.quantile(returns["real"], (0.005, 0.995))
    if low == high:
        low, high = low - 1e-4, high + 1e-4
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, values in returns.items():
        hist, edges = np.histogram(values[np.isfinite(values)], bins=70, range=(low, high))
        axes[0].stairs(hist / values.size, 100 * edges, label=label)
    axes[0].set(xlabel="Daily log return (%)", ylabel="Probability per bin", title="Display range based on real returns")
    axes[0].legend()
    for label, trace in traces.items():
        axes[1].plot(np.linspace(0, 1, len(trace)), trace, alpha=0.45, label=label)
    handles, labels = axes[1].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axes[1].legend(unique.values(), unique.keys())
    axes[1].set(xlabel="Sampling progress", ylabel="Standardized state", title="Example sampling trajectories")
    fig.tight_layout()
    fig.savefig(out / "one_day.png", dpi=140)
    plt.close(fig)


def rollout(model, history, horizon, repeats, steps, seed):
    state = np.repeat(history, repeats, axis=0)
    outcome = np.full((len(state), horizon, state.shape[-1]), np.nan, dtype=np.float32)
    active = np.ones(len(state), dtype=bool)
    for day in range(horizon):
        if not active.any():
            break
        generated, _ = model.draw(state[active], 1, steps, seed + day)
        result = generated[:, 0]
        outcome[active, day] = result
        state[active] = np.concatenate((state[active, 1:], result[:, None]), axis=1)
        active &= np.isfinite(outcome[:, day]).all(axis=-1)
    return outcome.reshape(len(history), repeats, horizon, -1)
