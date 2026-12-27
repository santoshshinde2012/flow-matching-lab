"""Schedules, solvers, models, trainers and metrics."""

import torch

from poc.flow.data import GaussianMixture2D, load_digit_images
from poc.flow.metrics import mode_coverage, sliced_wasserstein, straightness
from poc.flow.models import DigitConvVelocity, TimeMLP, TwoTimeMLP, count_parameters
from poc.flow.schedules import LogitNormalTime, OptimalTransportPath, UniformTime, VPDiffusionPath
from poc.flow.solvers import EulerSolver, HeunSolver, MidpointSolver
from poc.flow.trainers import FlowMatchingTrainer, TrainConfig


def test_ot_path_endpoints_and_velocity() -> None:
    x0 = torch.tensor([[-2.0, -1.0]])
    x1 = torch.tensor([[2.0, 1.0]])
    path = OptimalTransportPath()
    xt, _ = path.interpolate(x0, x1, torch.tensor([0.0]))
    assert torch.allclose(xt, x0)
    xt, _ = path.interpolate(x0, x1, torch.tensor([1.0]))
    assert torch.allclose(xt, x1)
    xt, u = path.interpolate(x0, x1, torch.tensor([0.5]))
    assert torch.allclose(xt, torch.zeros(1, 2))
    assert torch.allclose(u, torch.tensor([[4.0, 2.0]]))


def test_vp_path_goes_from_noise_to_data() -> None:
    path = VPDiffusionPath()
    x0 = torch.randn(64, 2)
    x1 = torch.randn(64, 2) + 3
    near_noise, _ = path.interpolate(x0, x1, torch.zeros(64))
    near_data, eps = path.interpolate(x0, x1, torch.ones(64))
    assert (near_noise - x0).abs().mean() < (near_noise - x1).abs().mean()
    assert (near_data - x1).abs().mean() < 0.1
    assert torch.equal(eps, x0)


def test_time_samplers_stay_in_unit_interval() -> None:
    g = torch.Generator().manual_seed(0)
    for sampler in (UniformTime(), LogitNormalTime()):
        t = sampler.sample(5000, g)
        assert float(t.min()) >= 0 and float(t.max()) <= 1
    ln = LogitNormalTime().sample(20000, g)
    assert abs(float(ln.mean()) - 0.5) < 0.02
    assert float(((ln > 0.4) & (ln < 0.6)).float().mean()) > 0.3


def test_solvers_integrate_constant_velocity_exactly() -> None:
    def field(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(x) * 2

    x = torch.zeros(4, 2)
    for solver in (EulerSolver(), MidpointSolver(), HeunSolver()):
        y, path = solver.integrate(field, x, 8, trajectory=True)
        assert torch.allclose(y, torch.full((4, 2), 2.0))
        assert len(path) >= 2


def test_models_output_shapes() -> None:
    x = torch.randn(5, 2)
    t = torch.rand(5)
    assert TimeMLP()(x, t).shape == (5, 2)
    assert TwoTimeMLP()(x, t, t + 0.1).shape == (5, 2)
    img = torch.randn(3, 64)
    assert DigitConvVelocity()(img, t[:3]).shape == (3, 64)
    assert DigitConvVelocity(two_time=True)(img, t[:3], t[:3]).shape == (3, 64)
    assert count_parameters(TimeMLP()) > 0


def test_digits_are_scaled_and_complete() -> None:
    x, y = load_digit_images()
    assert x.shape == (1797, 64)
    assert float(x.min()) == -1.0 and float(x.max()) == 1.0
    assert int(y.max()) == 9


def test_metrics_are_zero_for_identical_samples() -> None:
    a = GaussianMixture2D().sample(500, torch.Generator().manual_seed(1))
    assert sliced_wasserstein(a, a) == 0.0
    cov = mode_coverage(a, GaussianMixture2D().centers())
    assert cov["modes_covered"] == 8
    line = [torch.zeros(3, 2) + k / 4 for k in range(5)]
    st = straightness(line)
    assert st["straightness_error"] < 1e-10
    assert abs(st["path_length_ratio"] - 1) < 1e-5


def test_flow_matching_training_reduces_loss() -> None:
    data = GaussianMixture2D()
    model = TimeMLP(hidden=64)
    losses = FlowMatchingTrainer(data.sample, 2, "cpu", TrainConfig(steps=300, batch=256)).fit(
        model
    )
    assert losses[-1] < losses[0]
