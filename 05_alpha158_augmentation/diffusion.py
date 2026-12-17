"""Window-level conditional and unconditional Gaussian diffusion."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Denoiser(nn.Module):
    def __init__(self, factors, width):
        super().__init__()
        self.input = nn.Conv1d(factors * 2, width, 3, padding=1)
        self.cond = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width))
        self.body = nn.Sequential(nn.GroupNorm(4, width), nn.SiLU(),
                                  nn.Conv1d(width, width, 5, padding=2),
                                  nn.GroupNorm(4, width), nn.SiLU(),
                                  nn.Conv1d(width, factors, 3, padding=1))

    def forward(self, values, observed, time, labels):
        angle = time * torch.pi
        context = torch.stack((time, angle.sin(), angle.cos(), labels, labels.square()), dim=1)
        panel = torch.cat((values, observed.to(values.dtype)), dim=-1).transpose(1, 2)
        return self.body(self.input(panel) + self.cond(context).unsqueeze(-1)).transpose(1, 2)


def cosine_schedule(device, steps=1000):
    t = torch.linspace(0, 1, steps + 1, dtype=torch.float64, device=device)
    curve = (((t + 0.008) / 1.008) * math.pi / 2).cos().square()
    beta = (1 - curve[1:] / curve[:-1]).clamp(max=0.999)
    return torch.cat((curve.new_ones(1), (1 - beta).cumprod(0))).float()


def noise_like(values, rng):
    return torch.randn(values.shape, dtype=values.dtype, device=values.device, generator=rng)


def forward_noise(values, mask, noise, alpha):
    return (alpha.sqrt() * values + (1 - alpha).sqrt() * noise).masked_fill(~mask, 0)


def fit_denoiser(data, keys, y, args, device, rng):
    torch.manual_seed(args.seed + 3)
    model = Denoiser(data.features.shape[-1], args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = cosine_schedule(device)
    history = []
    for epoch in range(args.diffusion_epochs):
        model.train()
        total, seen = 0.0, 0
        shuffle = torch.randperm(len(keys), generator=rng, device=device).cpu().numpy()
        for start in range(0, len(keys), args.batch_size):
            index = shuffle[start:start + args.batch_size]
            values = torch.as_tensor(data.inputs(keys[index]), device=device)
            observed = torch.isfinite(values)
            values = values.masked_fill(~observed, 0)
            labels = torch.as_tensor(y[index], device=device)
            step = torch.randint(1, len(schedule), (len(index),), device=device, generator=rng)
            noise = noise_like(values, rng)
            current = forward_noise(values, observed, noise, schedule[step, None, None])
            predicted = model(current, observed, step / (len(schedule) - 1), labels)
            errors = (predicted - noise).square().masked_fill(~observed, 0)
            loss = errors.sum() / observed.sum().clamp(min=1)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite diffusion loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(index)
            seen += len(index)
        history.append(total / seen)
        print(f"Diffusion epoch {epoch + 1}/{args.diffusion_epochs}, noise loss {history[-1]:.6f}", flush=True)
    return model.eval(), schedule, history


@torch.inference_mode()
def edit(model, schedule, values, observed, labels, args, rng):
    step = args.noise_step
    current = forward_noise(values, observed, noise_like(values, rng), schedule[step])
    grid = [i * step // args.sample_steps for i in range(args.sample_steps, -1, -1)]
    for now, after in zip(grid, grid[1:]):
        alpha, next_alpha = schedule[now], schedule[after]
        time = values.new_full((len(values),), now / (len(schedule) - 1))
        noise = model(current, observed, time, labels)
        clean = (current - (1 - alpha).sqrt() * noise) / alpha.sqrt()
        current = (next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * noise).masked_fill(~observed, 0)
    return current


def match_rms(delta, observed, strength):
    """Match per-window perturbation RMS over observed Alpha158 entries."""
    delta = delta.masked_fill(~observed, 0)
    size = (delta.square().sum((1, 2)) / observed.sum((1, 2)).clamp(min=1)).sqrt()
    scale = torch.where(size > 1e-8, strength / size, 0)
    return delta * scale[:, None, None]
