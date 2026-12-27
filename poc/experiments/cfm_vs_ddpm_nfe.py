"""How do OT-CFM and DDPM compare on the 8-Gaussian mixture as the NFE budget changes?"""

from typing import Any, ClassVar

import torch

from ..environment import device
from .base import Experiment
from .common import (
    cfm_model,
    ddpm_model,
    eval_noise,
    flow_points,
    quality,
    r4,
    reference_points,
    timed_ms,
)

NFES = (1, 2, 4, 8, 16, 32, 64)


class CfmVsDdpmNfe(Experiment):
    name: ClassVar[str] = "02_cfm_vs_ddpm_nfe"

    def run(self) -> Any:
        from ..flow.solvers import DDPMReverseSampler, EulerSolver, FlowSampler

        cfm = FlowSampler(cfm_model(), EulerSolver())
        ddpm = DDPMReverseSampler(ddpm_model(), generator=torch.Generator().manual_seed(3))
        rows = []
        clouds: dict[str, Any] = {}
        for label, sampler in (("OT-CFM (Euler)", cfm), ("DDPM (ancestral)", ddpm)):
            for nfe in NFES:
                z = eval_noise()
                y, ms = timed_ms(lambda s=sampler, z=z, n=nfe: s.sample(z, n))
                rows.append({"model": label, "nfe": nfe, **quality(y), "ms_per_2000": r4(ms)})
                if nfe in (1, 4, 64):
                    clouds[f"{label}|{nfe}"] = [
                        [round(float(a), 3), round(float(b), 3)] for a, b in y[:600].detach().cpu()
                    ]
        assert device()
        return {
            "nfes": list(NFES),
            "rows": rows,
            "clouds": clouds,
            "reference": reference_points(),
            "cfm_many_steps": flow_points(cfm_model()),
        }
