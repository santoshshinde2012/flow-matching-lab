"""Contracts for velocity fields, schedules, ODE solvers and samplers."""

from typing import Protocol

import torch


class VelocityField(Protocol):
    """An instantaneous velocity v(x, t)."""

    def __call__(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor: ...


class AverageVelocityField(Protocol):
    """An average velocity u(x, t, r) over the interval from t to a later time r."""

    def __call__(self, x: torch.Tensor, t: torch.Tensor, r: torch.Tensor) -> torch.Tensor: ...


class Schedule(Protocol):
    """A probability path x_t between noise x_0 and data x_1, with its target velocity."""

    def interpolate(
        self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class TimeSampler(Protocol):
    """Draws training times t in [0, 1]."""

    def sample(self, n: int, generator: torch.Generator) -> torch.Tensor: ...


class ODESolver(Protocol):
    """Integrates dx/dt = v(x, t) from t = 0 to t = 1 with a fixed budget of evaluations."""

    evaluations_per_step: int

    def integrate(
        self, field: VelocityField, x: torch.Tensor, nfe: int, *, trajectory: bool = False
    ) -> tuple[torch.Tensor, list[torch.Tensor]]: ...


class Sampler(Protocol):
    """Turns noise into samples with a given number of network evaluations (NFE)."""

    def sample(self, noise: torch.Tensor, nfe: int) -> torch.Tensor: ...
