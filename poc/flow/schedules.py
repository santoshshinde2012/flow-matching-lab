"""Probability paths and timestep sampling."""

import math

import torch


def _column(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1, *([1] * (x.dim() - 1)))


class OptimalTransportPath:
    """The linear (optimal-transport) path x_t = (1 - t) x_0 + t x_1, target velocity x_1 - x_0."""

    name = "OT linear"

    def interpolate(
        self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tc = _column(t, x0)
        return (1 - tc) * x0 + tc * x1, x1 - x0


class VPDiffusionPath:
    """The variance-preserving path of DDPM, x_t = sqrt(abar) x_1 + sqrt(1 - abar) x_0.

    Here t = 0 is noise and t = 1 is data, so the DDPM time runs backwards: s = 1 - t.
    abar follows a linear beta schedule with 1000 steps, from 1e-4 to 0.02.
    """

    name = "VP-DDPM"

    def __init__(self, steps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> None:
        self.steps = steps
        betas = torch.linspace(beta_start, beta_end, steps, dtype=torch.float64)
        self.alpha_bar = torch.cumprod(1 - betas, 0).float()

    def alpha_bar_at(self, t: torch.Tensor) -> torch.Tensor:
        """abar at continuous flow time t, by linear lookup on the discrete schedule."""
        pos = ((1 - t) * (self.steps - 1)).clamp(0, self.steps - 1)
        lo = pos.floor().long()
        hi = (lo + 1).clamp(max=self.steps - 1)
        ab = self.alpha_bar.to(t.device)
        w = pos - lo.float()
        return ab[lo] * (1 - w) + ab[hi] * w

    def interpolate(
        self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return x_t and the noise x_0, which is the DDPM epsilon-prediction target."""
        ab = _column(self.alpha_bar_at(t), x0)
        return ab.sqrt() * x1 + (1 - ab).sqrt() * x0, x0


class UniformTime:
    """t drawn evenly from [0, 1]."""

    name = "uniform"

    def sample(self, n: int, generator: torch.Generator) -> torch.Tensor:
        return torch.rand(n, generator=generator)


class LogitNormalTime:
    """t = sigmoid(N(m, s^2)), the timestep sampling used by Stable Diffusion 3.

    With m = 0 and s = 1 it puts more weight on the middle of the path, near t = 0.5.
    """

    name = "logit-normal"

    def __init__(self, mean: float = 0.0, std: float = 1.0) -> None:
        self.mean = mean
        self.std = std

    def sample(self, n: int, generator: torch.Generator) -> torch.Tensor:
        z = torch.randn(n, generator=generator) * self.std + self.mean
        return torch.sigmoid(z)

    def density(self, t: float) -> float:
        """Density of the logit-normal distribution at t, for charts."""
        logit = math.log(t / (1 - t))
        z = (logit - self.mean) / self.std
        return math.exp(-0.5 * z * z) / (self.std * math.sqrt(2 * math.pi) * t * (1 - t))
