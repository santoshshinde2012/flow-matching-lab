"""Trainers: OT conditional flow matching, DDPM epsilon prediction, reflow, and shortcut."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from .base import TimeSampler
from .schedules import OptimalTransportPath, UniformTime, VPDiffusionPath

DataFn = Callable[[int, torch.Generator], torch.Tensor]
Pairs = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 3000
    batch: int = 512
    lr: float = 2e-3
    seed: int = 0


def _optimize(model: nn.Module, cfg: TrainConfig) -> tuple[torch.optim.Optimizer, object]:
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
    return opt, sched


class FlowMatchingTrainer:
    """OT conditional flow matching: regress v(x_t, t) onto x_1 - x_0.

    With pairs=None the noise x_0 and the data x_1 are drawn independently (1-rectified flow).
    With pairs, x_0 and x_1 come from coupled pairs, as in reflow.
    """

    def __init__(
        self,
        data: DataFn,
        dim: int,
        device: str,
        cfg: TrainConfig | None = None,
        time_sampler: TimeSampler | None = None,
        pairs: Pairs | None = None,
    ) -> None:
        self.data = data
        self.dim = dim
        self.device = device
        self.cfg = cfg or TrainConfig()
        self.time_sampler = time_sampler or UniformTime()
        self.pairs = pairs
        self.path = OptimalTransportPath()

    def _batch(self, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.cfg.batch
        if self.pairs is None:
            return torch.randn(n, self.dim, generator=gen), self.data(n, gen)
        x0, x1 = self.pairs
        idx = torch.randint(0, x0.shape[0], (n,), generator=gen)
        return x0[idx], x1[idx]

    def fit(self, model: nn.Module) -> list[float]:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        gen = torch.Generator().manual_seed(cfg.seed)
        model.to(self.device).train()
        opt, sched = _optimize(model, cfg)
        losses: list[float] = []
        for step in range(cfg.steps):
            x0, x1 = self._batch(gen)
            t = self.time_sampler.sample(cfg.batch, gen)
            x0, x1, t = x0.to(self.device), x1.to(self.device), t.to(self.device)
            xt, target = self.path.interpolate(x0, x1, t)
            loss = ((model(xt, t) - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()  # type: ignore[attr-defined]
            if step % 100 == 0 or step == cfg.steps - 1:
                losses.append(float(loss.detach()))
        model.eval()
        return losses


class DDPMTrainer:
    """DDPM training: regress the network onto the noise that was added to the data."""

    def __init__(self, data: DataFn, dim: int, device: str, cfg: TrainConfig | None = None) -> None:
        self.data = data
        self.dim = dim
        self.device = device
        self.cfg = cfg or TrainConfig()
        self.path = VPDiffusionPath()

    def fit(self, model: nn.Module) -> list[float]:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        gen = torch.Generator().manual_seed(cfg.seed)
        model.to(self.device).train()
        opt, sched = _optimize(model, cfg)
        abar = self.path.alpha_bar.to(self.device)
        losses: list[float] = []
        for step in range(cfg.steps):
            x1 = self.data(cfg.batch, gen).to(self.device)
            k = torch.randint(0, self.path.steps, (cfg.batch,), generator=gen).to(self.device)
            eps = torch.randn(cfg.batch, self.dim, generator=gen).to(self.device)
            ab = abar[k].reshape(-1, *([1] * (x1.dim() - 1)))
            xt = ab.sqrt() * x1 + (1 - ab).sqrt() * eps
            loss = ((model(xt, k.float() / self.path.steps) - eps) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()  # type: ignore[attr-defined]
            if step % 100 == 0 or step == cfg.steps - 1:
                losses.append(float(loss.detach()))
        model.eval()
        return losses


class ReflowTrainer:
    """Reflow: couple each noise x_0 with the sample a trained flow produces from it.

    The pairs (x_0, x_1) are then used to train a new flow, called 2-rectified flow.
    """

    def __init__(self, device: str, coupling_steps: int = 100) -> None:
        self.device = device
        self.coupling_steps = coupling_steps

    @torch.no_grad()
    def make_pairs(
        self, field: nn.Module, n: int, dim: int, seed: int = 7
    ) -> Pairs:
        gen = torch.Generator().manual_seed(seed)
        x0 = torch.randn(n, dim, generator=gen)
        x = x0.to(self.device)
        dt = 1.0 / self.coupling_steps
        for k in range(self.coupling_steps):
            t = torch.full((n,), k * dt, device=self.device)
            x = x + dt * field(x, t)
        return x0, x.cpu()

    def fit(self, model: nn.Module, pairs: Pairs, data: DataFn, dim: int, cfg: TrainConfig) -> None:
        FlowMatchingTrainer(data, dim, self.device, cfg, pairs=pairs).fit(model)


class ShortcutTrainer:
    """Self-consistent average velocity u(x_t, t, r), in the style of shortcut models.

    A share of each batch trains u(x_t, t, t) to match x_1 - x_0, as in flow matching.
    The rest trains self-consistency: one jump of size d should equal two jumps of size d / 2,
    u(x_t, t, t + d) = [u(x_t, t, t + d/2) + u(x_mid, t + d/2, t + d)] / 2.
    Step sizes d are 1, 1/2, ..., 1/64, and t lies on a grid of spacing d.
    """

    def __init__(
        self,
        data: DataFn,
        dim: int,
        device: str,
        cfg: TrainConfig | None = None,
        bootstrap_fraction: float = 0.25,
        levels: int = 7,
    ) -> None:
        self.data = data
        self.dim = dim
        self.device = device
        self.cfg = cfg or TrainConfig()
        self.bootstrap_fraction = bootstrap_fraction
        self.levels = levels
        self.path = OptimalTransportPath()

    def fit(self, model: nn.Module) -> list[float]:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        gen = torch.Generator().manual_seed(cfg.seed)
        model.to(self.device).train()
        opt, sched = _optimize(model, cfg)
        nb = int(cfg.batch * self.bootstrap_fraction)
        nf = cfg.batch - nb
        losses: list[float] = []
        for step in range(cfg.steps):
            x1 = self.data(nf, gen)
            x0 = torch.randn(nf, self.dim, generator=gen)
            t = torch.rand(nf, generator=gen)
            x0, x1, t = x0.to(self.device), x1.to(self.device), t.to(self.device)
            xt, target = self.path.interpolate(x0, x1, t)
            loss_flow = ((model(xt, t, t) - target) ** 2).mean()

            x1b = self.data(nb, gen)
            x0b = torch.randn(nb, self.dim, generator=gen)
            level = torch.randint(0, self.levels, (nb,), generator=gen)
            d = 2.0 ** (-level.float())
            tb = torch.floor(torch.rand(nb, generator=gen) / d) * d
            xtb, _ = self.path.interpolate(x0b, x1b, tb)
            xtb, tb, d = xtb.to(self.device), tb.to(self.device), d.to(self.device)
            with torch.no_grad():
                s1 = model(xtb, tb, tb + d / 2)
                mid = xtb + (d / 2).reshape(-1, *([1] * (xtb.dim() - 1))) * s1
                s2 = model(mid, tb + d / 2, tb + d)
                boot_target = 0.5 * (s1 + s2)
            loss_boot = ((model(xtb, tb, tb + d) - boot_target) ** 2).mean()

            loss = loss_flow + loss_boot
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()  # type: ignore[attr-defined]
            if step % 100 == 0 or step == cfg.steps - 1:
                losses.append(float(loss.detach()))
        model.eval()
        return losses
