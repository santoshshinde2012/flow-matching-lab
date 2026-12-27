"""How does the OT path work by hand, and why do crossing pairs bend the average velocity?"""

from typing import Any, ClassVar

import torch

from ..flow.schedules import OptimalTransportPath
from .base import Experiment

# Two noise points and two data points.
SOURCES = torch.tensor([[-2.0, -1.0], [-2.0, 1.0]], dtype=torch.float64)
TARGETS = torch.tensor([[2.0, 1.0], [2.0, -1.0]], dtype=torch.float64)
KERNEL_STD = 0.05


def _pairs(coupling: str) -> list[tuple[int, int, float]]:
    if coupling == "independent":
        return [(i, j, 0.25) for i in range(2) for j in range(2)]
    # Non-crossing coupling: (-2, -1) -> (2, -1) and (-2, 1) -> (2, 1).
    return [(0, 1, 0.5), (1, 0, 0.5)]


def marginal_velocity(x: torch.Tensor, t: float, coupling: str) -> torch.Tensor:
    """v*(x, t) = E[x_1 - x_0 | x_t = x], a kernel average over the pairs that can reach x."""
    num = torch.zeros_like(x)
    den = torch.zeros(x.shape[0], dtype=torch.float64)
    var = ((1 - t) ** 2 + t**2) * KERNEL_STD**2
    for i, j, w in _pairs(coupling):
        mu = (1 - t) * SOURCES[i] + t * TARGETS[j]
        k = w * torch.exp(-((x - mu) ** 2).sum(-1) / (2 * var))
        num = num + k[:, None] * (TARGETS[j] - SOURCES[i])
        den = den + k
    return num / den[:, None]


def _round(x: torch.Tensor) -> list[float]:
    return [round(float(v), 4) for v in x.reshape(-1)]


def euler_trace(start: torch.Tensor, coupling: str, steps: int = 4) -> dict[str, Any]:
    x = start.clone()
    rows = []
    points = [x.clone()]
    for k in range(steps):
        t = k / steps
        v = marginal_velocity(x, t, coupling)
        rows.append({"t": round(t, 2), "x": _round(x), "v": _round(v)})
        x = x + v / steps
        points.append(x.clone())
    rows.append({"t": 1.0, "x": _round(x), "v": None})
    pts = torch.cat(points)
    length = float((pts[1:] - pts[:-1]).norm(dim=1).sum())
    disp = float((pts[-1] - pts[0]).norm())
    return {
        "coupling": coupling,
        "rows": rows,
        "path": [_round(p) for p in pts],
        "path_length_ratio": round(length / disp, 4),
    }


def by_hand() -> dict[str, Any]:
    path = OptimalTransportPath()
    x0 = torch.tensor([[-2.0, -1.0]], dtype=torch.float64)
    x1 = torch.tensor([[2.0, 1.0]], dtype=torch.float64)
    interpolation = []
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        xt, u = path.interpolate(x0, x1, torch.tensor([t], dtype=torch.float64))
        interpolation.append({"t": t, "x_t": _round(xt), "target_velocity": _round(u)})

    origin = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    crossing = []
    for i, j in ((0, 0), (1, 1)):
        xt, u = path.interpolate(
            SOURCES[i : i + 1], TARGETS[j : j + 1], torch.tensor([0.5], dtype=torch.float64)
        )
        crossing.append(
            {
                "pair": f"({_fmt(SOURCES[i])}) -> ({_fmt(TARGETS[j])})",
                "x_t_at_half": _round(xt),
                "velocity": _round(u),
            }
        )
    avg = marginal_velocity(origin, 0.5, "independent")
    start = SOURCES[0:1].clone()
    return {
        "x0": _round(x0),
        "x1": _round(x1),
        "interpolation": interpolation,
        "sources": [_round(s) for s in SOURCES],
        "targets": [_round(s) for s in TARGETS],
        "crossing_pairs_at_half": crossing,
        "average_velocity_at_origin_half": _round(avg),
        "euler_independent": euler_trace(start, "independent"),
        "euler_non_crossing": euler_trace(start, "non-crossing"),
    }


def _fmt(v: torch.Tensor) -> str:
    return ", ".join(f"{float(q):g}" for q in v)


class ByHand(Experiment):
    name: ClassVar[str] = "01_by_hand"

    def run(self) -> Any:
        return by_hand()
