"""Neural velocity fields: time MLPs, a two-time average-velocity field, and a conv net."""

import math

import torch
from torch import nn


class FourierTime(nn.Module):
    """Turn a scalar time into sin and cos features at several frequencies."""

    def __init__(self, features: int = 16, max_freq: float = 1000.0) -> None:
        super().__init__()
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(max_freq), features)))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        freqs = self.freqs
        assert isinstance(freqs, torch.Tensor)
        angles = t.reshape(-1, 1) * freqs.reshape(1, -1) * 2 * math.pi
        return torch.cat([angles.sin(), angles.cos()], dim=1)


def _mlp(inp: int, hidden: int, out: int, layers: int = 3) -> nn.Sequential:
    blocks: list[nn.Module] = [nn.Linear(inp, hidden), nn.SiLU()]
    for _ in range(layers - 1):
        blocks += [nn.Linear(hidden, hidden), nn.SiLU()]
    blocks.append(nn.Linear(hidden, out))
    return nn.Sequential(*blocks)


class TimeMLP(nn.Module):
    """v_theta(x_t, t): an MLP that sees x and a Fourier embedding of t."""

    def __init__(self, dim: int = 2, hidden: int = 128, layers: int = 3) -> None:
        super().__init__()
        self.time = FourierTime()
        self.net = _mlp(dim + 32, hidden, dim, layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(torch.cat([x, self.time(t)], dim=1))
        return out


class TwoTimeMLP(nn.Module):
    """u_theta(x_t, t, r): average velocity from t to r, for MeanFlow / Shortcut training.

    When r = t it acts as the instantaneous velocity.
    """

    def __init__(self, dim: int = 2, hidden: int = 128, layers: int = 3) -> None:
        super().__init__()
        self.time = FourierTime()
        self.net = _mlp(dim + 64, hidden, dim, layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(torch.cat([x, self.time(t), self.time(r)], dim=1))
        return out


class DigitConvVelocity(nn.Module):
    """A small convolutional velocity field for 8x8 images, conditioned on one or two times."""

    def __init__(self, channels: int = 32, two_time: bool = False) -> None:
        super().__init__()
        self.two_time = two_time
        self.time = FourierTime()
        tdim = 32 * (2 if two_time else 1)
        self.inp = nn.Conv2d(1, channels, 3, padding=1)
        self.film = nn.Linear(tdim, 2 * channels)
        self.mid = nn.Conv2d(channels, channels, 3, padding=1)
        self.film2 = nn.Linear(tdim, 2 * channels)
        self.out = nn.Conv2d(channels, 1, 3, padding=1)
        self.act = nn.SiLU()

    def _modulate(self, h: torch.Tensor, film: nn.Linear, temb: torch.Tensor) -> torch.Tensor:
        scale, shift = film(temb).chunk(2, dim=1)
        return h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, r: torch.Tensor | None = None
    ) -> torch.Tensor:
        temb = self.time(t)
        if self.two_time:
            temb = torch.cat([temb, self.time(r if r is not None else t)], dim=1)
        h = x.reshape(-1, 1, 8, 8)
        h = self.act(self._modulate(self.inp(h), self.film, temb))
        h = self.act(self._modulate(self.mid(h), self.film2, temb))
        out: torch.Tensor = self.out(h)
        return out.reshape(x.shape[0], -1)


class InstantVelocity(nn.Module):
    """Wrap a two-time field as an instantaneous field by setting r = t."""

    def __init__(self, model: TwoTimeMLP | DigitConvVelocity) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.model(x, t, t)
        return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
