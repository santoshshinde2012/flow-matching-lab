"""Does reflow straighten the paths of rectified flow, and does it help at few steps?"""

from typing import Any, ClassVar

import torch

from ..flow.metrics import straightness
from ..flow.solvers import EulerSolver, FlowSampler
from .base import Experiment
from .common import cfm_model, eval_noise, flow_points, quality, r4, reflow_model

NFES = (1, 2, 4, 8, 16)
TRACE_STEPS = 128


def _trajectories(model: torch.nn.Module, n: int = 24) -> list[list[list[float]]]:
    z = eval_noise(n, seed=77)
    path = FlowSampler(model, EulerSolver()).trajectory(z, TRACE_STEPS)
    stacked = torch.stack(path).detach().cpu()  # steps, n, 2
    return [
        [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in stacked[:, i]] for i in range(n)
    ]


class RectifiedFlowReflow(Experiment):
    name: ClassVar[str] = "03_rectified_flow_reflow"

    def run(self) -> Any:
        out: dict[str, Any] = {"nfes": list(NFES), "trace_steps": TRACE_STEPS, "models": []}
        for label, model in (
            ("1-rectified flow", cfm_model()),
            ("2-rectified flow (reflow)", reflow_model()),
        ):
            sampler = FlowSampler(model, EulerSolver())
            path = sampler.trajectory(eval_noise(), TRACE_STEPS)
            st = straightness(path)
            rows = []
            clouds = {}
            for nfe in NFES:
                y = sampler.sample(eval_noise(), nfe)
                rows.append({"nfe": nfe, **quality(y)})
                if nfe in (1, 2):
                    clouds[str(nfe)] = [
                        [round(float(a), 3), round(float(b), 3)] for a, b in y[:600].detach().cpu()
                    ]
            out["models"].append(
                {
                    "model": label,
                    "straightness_error": r4(st["straightness_error"]),
                    "path_length_ratio": r4(st["path_length_ratio"]),
                    "rows": rows,
                    "clouds": clouds,
                    "trajectories": _trajectories(model),
                    "many_steps": flow_points(model),
                }
            )
        return out
