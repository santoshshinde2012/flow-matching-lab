"""Data: an 8-Gaussian mixture in 2D, a ring, and the real 8x8 digits from scikit-learn."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GaussianMixture2D:
    """Eight small Gaussians placed evenly on a circle."""

    modes: int = 8
    radius: float = 2.0
    std: float = 0.1

    def centers(self) -> torch.Tensor:
        angles = torch.arange(self.modes) * (2 * math.pi / self.modes)
        return torch.stack([self.radius * torch.cos(angles), self.radius * torch.sin(angles)], 1)

    def sample(self, n: int, generator: torch.Generator) -> torch.Tensor:
        idx = torch.randint(0, self.modes, (n,), generator=generator)
        return self.centers()[idx] + self.std * torch.randn(n, 2, generator=generator)


@dataclass(frozen=True)
class Ring2D:
    """Points spread evenly around a circle, with a little noise."""

    radius: float = 2.0
    std: float = 0.1

    def sample(self, n: int, generator: torch.Generator) -> torch.Tensor:
        angles = torch.rand(n, generator=generator) * 2 * math.pi
        pts = torch.stack([self.radius * torch.cos(angles), self.radius * torch.sin(angles)], 1)
        return pts + self.std * torch.randn(n, 2, generator=generator)


def noise(n: int, dim: int, generator: torch.Generator) -> torch.Tensor:
    """The source distribution: standard Gaussian noise."""
    return torch.randn(n, dim, generator=generator)


def load_digit_images() -> tuple[torch.Tensor, torch.Tensor]:
    """Real 8x8 handwritten digits from scikit-learn, scaled to [-1, 1]. Nothing is downloaded."""
    from sklearn.datasets import load_digits

    data = load_digits()
    x = torch.tensor(data.data, dtype=torch.float32) / 8.0 - 1.0
    y = torch.tensor(data.target, dtype=torch.long)
    return x, y


class DigitSet:
    """Draws random real digits for training."""

    def __init__(self) -> None:
        self.images, self.labels = load_digit_images()

    def sample(self, n: int, generator: torch.Generator) -> torch.Tensor:
        idx = torch.randint(0, self.images.shape[0], (n,), generator=generator)
        return self.images[idx]
