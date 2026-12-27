"""How well do OT-CFM, 2-rectified flow and a shortcut model generate real 8x8 digits?"""

from functools import cache
from typing import Any, ClassVar

import torch
from torch import nn

from ..environment import device
from ..flow.data import DigitSet
from ..flow.metrics import frechet_distance, knn_scores, nearest_real_mse
from ..flow.models import TimeMLP, TwoTimeMLP
from ..flow.solvers import AverageVelocitySampler, EulerSolver, FlowSampler
from ..flow.trainers import FlowMatchingTrainer, ReflowTrainer, ShortcutTrainer, TrainConfig
from .base import Experiment
from .common import r4

NFES = (1, 2, 4, 16)
STEPS = 3000
SHORTCUT_STEPS = 3000
N_EVAL = 1000


@cache
def digits() -> DigitSet:
    return DigitSet()


def _data(n: int, gen: torch.Generator) -> torch.Tensor:
    return digits().sample(n, gen)


@cache
def digit_cfm() -> nn.Module:
    model = TimeMLP(dim=64, hidden=256)
    FlowMatchingTrainer(_data, 64, device(), TrainConfig(steps=STEPS, batch=256)).fit(model)
    return model


@cache
def digit_reflow() -> nn.Module:
    pairs = ReflowTrainer(device(), coupling_steps=64).make_pairs(digit_cfm(), 8000, 64)
    model = TimeMLP(dim=64, hidden=256)
    ReflowTrainer(device()).fit(
        model, pairs, _data, 64, TrainConfig(steps=STEPS, batch=256, seed=1)
    )
    return model


@cache
def digit_shortcut() -> nn.Module:
    model = TwoTimeMLP(dim=64, hidden=256)
    ShortcutTrainer(_data, 64, device(), TrainConfig(steps=SHORTCUT_STEPS, batch=256)).fit(model)
    return model


def _grid(y: torch.Tensor, n: int = 8) -> list[list[float]]:
    imgs = y[:n].detach().cpu().clamp(-1, 1)
    return [[round(float(v), 3) for v in img] for img in imgs]


class DigitGeneration(Experiment):
    name: ClassVar[str] = "06_digit_generation"

    def run(self) -> Any:
        real, labels = digits().images, digits().labels
        gen = torch.Generator().manual_seed(5)
        models = []
        for label, sampler in (
            ("OT-CFM", FlowSampler(digit_cfm(), EulerSolver())),
            ("2-rectified flow", FlowSampler(digit_reflow(), EulerSolver())),
            ("MeanFlow / Shortcut", AverageVelocitySampler(digit_shortcut())),
        ):
            rows = []
            grids = {}
            for nfe in NFES:
                z = torch.randn(N_EVAL, 64, generator=gen).to(device())
                y = sampler.sample(z, nfe)
                knn = knn_scores(y, real, labels)
                rows.append(
                    {
                        "nfe": nfe,
                        "frechet_distance": r4(frechet_distance(y, real)),
                        "nearest_real_mse": r4(nearest_real_mse(y, real)),
                        "knn_realism": r4(float(knn["knn_realism"])),
                        "class_entropy": r4(float(knn["class_entropy"])),
                        "classes_covered": knn["classes_covered"],
                    }
                )
                grids[str(nfe)] = _grid(y)
            models.append({"model": label, "rows": rows, "grids": grids})
        perm = torch.randperm(real.shape[0], generator=torch.Generator().manual_seed(1))
        half = real.shape[0] // 2
        a, b = real[perm[:half]], real[perm[half:]]
        return {
            "nfes": list(NFES),
            "dataset": "sklearn.datasets.load_digits",
            "n_real": int(real.shape[0]),
            "models": models,
            "real_split_reference": {
                "frechet_distance": r4(frechet_distance(a, b)),
                "nearest_real_mse": r4(nearest_real_mse(a, b)),
            },
            "real_examples": _grid(real[perm], 8),
        }
