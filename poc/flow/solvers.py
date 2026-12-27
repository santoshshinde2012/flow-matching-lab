"""ODE solvers for flow models, and the DDPM reverse sampler."""

import torch

from .base import AverageVelocityField, VelocityField
from .schedules import VPDiffusionPath


class EulerSolver:
    """One evaluation per step: x <- x + dt * v(x, t)."""

    evaluations_per_step = 1

    @torch.no_grad()
    def integrate(
        self, field: VelocityField, x: torch.Tensor, nfe: int, *, trajectory: bool = False
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        dt = 1.0 / nfe
        path = [x.clone()] if trajectory else []
        for k in range(nfe):
            t = torch.full((x.shape[0],), k * dt, device=x.device)
            x = x + dt * field(x, t)
            if trajectory:
                path.append(x.clone())
        return x, path


class MidpointSolver:
    """Two evaluations per step: look at the velocity half a step ahead."""

    evaluations_per_step = 2

    @torch.no_grad()
    def integrate(
        self, field: VelocityField, x: torch.Tensor, nfe: int, *, trajectory: bool = False
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        steps = max(1, nfe // 2)
        dt = 1.0 / steps
        path = [x.clone()] if trajectory else []
        for k in range(steps):
            t = torch.full((x.shape[0],), k * dt, device=x.device)
            v1 = field(x, t)
            v = field(x + 0.5 * dt * v1, t + 0.5 * dt)
            x = x + dt * v
            if trajectory:
                path.append(x.clone())
        return x, path


class HeunSolver:
    """Two evaluations per step: average the velocity at the start and at an Euler guess."""

    evaluations_per_step = 2

    @torch.no_grad()
    def integrate(
        self, field: VelocityField, x: torch.Tensor, nfe: int, *, trajectory: bool = False
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        steps = max(1, nfe // 2)
        dt = 1.0 / steps
        path = [x.clone()] if trajectory else []
        for k in range(steps):
            t = torch.full((x.shape[0],), k * dt, device=x.device)
            v1 = field(x, t)
            v2 = field(x + dt * v1, t + dt)
            x = x + dt * 0.5 * (v1 + v2)
            if trajectory:
                path.append(x.clone())
        return x, path


class FlowSampler:
    """Sample a flow model with an ODE solver."""

    def __init__(self, field: VelocityField, solver: EulerSolver | MidpointSolver | HeunSolver):
        self.field = field
        self.solver = solver

    @torch.no_grad()
    def sample(self, noise: torch.Tensor, nfe: int) -> torch.Tensor:
        return self.solver.integrate(self.field, noise, nfe)[0]

    @torch.no_grad()
    def trajectory(self, noise: torch.Tensor, nfe: int) -> list[torch.Tensor]:
        return self.solver.integrate(self.field, noise, nfe, trajectory=True)[1]


class AverageVelocitySampler:
    """Sample a MeanFlow / Shortcut model: x_r = x_t + (r - t) u(x_t, t, r)."""

    def __init__(self, field: AverageVelocityField) -> None:
        self.field = field

    @torch.no_grad()
    def sample(self, noise: torch.Tensor, nfe: int) -> torch.Tensor:
        x = noise
        d = 1.0 / nfe
        for k in range(nfe):
            t = torch.full((x.shape[0],), k * d, device=x.device)
            x = x + d * self.field(x, t, t + d)
        return x


class DDPMReverseSampler:
    """The ancestral DDPM reverse sampler, with nfe evenly spaced steps.

    The network predicts the noise. Its time input is the DDPM noise level s / 1000,
    where 0 is clean data and 1 is pure noise. Each step goes from a noisier level to a cleaner one,
    using the posterior mean, and adds noise except at the last step.
    """

    def __init__(
        self,
        eps_model: VelocityField,
        path: VPDiffusionPath | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        self.eps_model = eps_model
        self.path = path or VPDiffusionPath()
        self.generator = generator

    @torch.no_grad()
    def sample(self, noise: torch.Tensor, nfe: int) -> torch.Tensor:
        x = noise
        steps = self.path.steps
        abar = self.path.alpha_bar
        levels = torch.linspace(steps - 1, 0, nfe).round().long().tolist()
        for i, s in enumerate(levels):
            t = torch.full((x.shape[0],), s / steps, device=x.device)
            eps = self.eps_model(x, t)
            prev = levels[i + 1] if i + 1 < len(levels) else -1
            ab_s = float(abar[s])
            ab_p = float(abar[prev]) if prev >= 0 else 1.0
            a = ab_s / ab_p
            beta = 1 - a
            mean = (x - beta / (1 - ab_s) ** 0.5 * eps) / a**0.5
            if prev >= 0:
                var = beta * (1 - ab_p) / (1 - ab_s)
                z = torch.randn(x.shape, generator=self.generator).to(x.device)
                mean = mean + var**0.5 * z
            x = mean
        return x
