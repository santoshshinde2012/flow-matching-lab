"""How do timestep sampling and the choice of ODE solver change quality at matched NFE?"""

from typing import Any, ClassVar

import torch

from ..flow.schedules import LogitNormalTime
from ..flow.solvers import EulerSolver, HeunSolver, MidpointSolver
from .base import Experiment
from .common import cfm_model, eval_noise, logit_normal_model, quality

NFES = (2, 4, 8, 16)


class ScheduleAndSolvers(Experiment):
    name: ClassVar[str] = "05_schedule_and_solvers"

    def run(self) -> Any:
        rows = []
        for tname, model in (
            ("uniform", cfm_model()),
            ("logit-normal", logit_normal_model()),
        ):
            for sname, solver in (
                ("Euler", EulerSolver()),
                ("Midpoint", MidpointSolver()),
                ("Heun", HeunSolver()),
            ):
                for nfe in NFES:
                    y = solver.integrate(model, eval_noise(), nfe)[0]
                    rows.append(
                        {"time_sampling": tname, "solver": sname, "nfe": nfe, **quality(y)}
                    )
        grid = torch.linspace(0.001, 0.999, 200)
        ln = LogitNormalTime()
        return {
            "nfes": list(NFES),
            "rows": rows,
            "logit_normal_density": [
                [round(float(t), 4), round(ln.density(float(t)), 4)] for t in grid
            ],
        }
