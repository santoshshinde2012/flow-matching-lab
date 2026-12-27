"""Can a self-consistent average-velocity model generate in one step, unlike vanilla OT-CFM?"""

from typing import Any, ClassVar

from ..flow.solvers import AverageVelocitySampler, EulerSolver, FlowSampler
from .base import Experiment
from .common import (
    cfm_model,
    eval_noise,
    quality,
    reflow_model,
    shortcut_model,
    shortcut_points,
)

NFES = (1, 2, 4, 8, 16)


class MeanflowShortcutOnestep(Experiment):
    name: ClassVar[str] = "04_meanflow_shortcut_onestep"

    def run(self) -> Any:
        models = []
        for label, sampler in (
            ("OT-CFM", FlowSampler(cfm_model(), EulerSolver())),
            ("2-rectified flow", FlowSampler(reflow_model(), EulerSolver())),
            ("MeanFlow / Shortcut", AverageVelocitySampler(shortcut_model())),
        ):
            rows = []
            clouds = {}
            for nfe in NFES:
                y = sampler.sample(eval_noise(), nfe)
                rows.append({"nfe": nfe, **quality(y)})
                if nfe == 1:
                    clouds["1"] = [
                        [round(float(a), 3), round(float(b), 3)] for a, b in y[:600].detach().cpu()
                    ]
            models.append({"model": label, "rows": rows, "clouds": clouds})
        return {
            "nfes": list(NFES),
            "models": models,
            "shortcut_one_step": shortcut_points(shortcut_model(), 1),
        }
