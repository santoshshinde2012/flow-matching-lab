"""Distances and quality measures for generated samples."""

import warnings

import numpy as np
import torch
from scipy import linalg


def sliced_wasserstein(
    a: torch.Tensor, b: torch.Tensor, projections: int = 256, seed: int = 0
) -> float:
    """Average 1D Wasserstein distance over random directions."""
    g = torch.Generator().manual_seed(seed)
    theta = torch.randn(a.shape[1], projections, generator=g)
    theta = theta / theta.norm(dim=0, keepdim=True)
    pa = (a.detach().cpu() @ theta).sort(dim=0).values
    pb = (b.detach().cpu() @ theta).sort(dim=0).values
    n = min(pa.shape[0], pb.shape[0])
    ia = torch.linspace(0, pa.shape[0] - 1, n).round().long()
    ib = torch.linspace(0, pb.shape[0] - 1, n).round().long()
    return float(((pa[ia] - pb[ib]) ** 2).mean().sqrt())


def rbf_mmd(a: torch.Tensor, b: torch.Tensor, bandwidth: float = 0.5) -> float:
    """Squared MMD with an RBF kernel, biased estimator, computed in blocks."""
    a = a.detach().cpu()
    b = b.detach().cpu()

    def kernel_mean(x: torch.Tensor, y: torch.Tensor) -> float:
        total = 0.0
        for i in range(0, x.shape[0], 1024):
            d = torch.cdist(x[i : i + 1024], y) ** 2
            total += float(torch.exp(-d / (2 * bandwidth**2)).sum())
        return total / (x.shape[0] * y.shape[0])

    return kernel_mean(a, a) + kernel_mean(b, b) - 2 * kernel_mean(a, b)


def mode_coverage(
    x: torch.Tensor, centers: torch.Tensor, radius: float = 0.3, min_share: float = 0.02
) -> dict[str, float | int | list[float]]:
    """How many modes are covered, and the share of samples that land near any mode."""
    d = torch.cdist(x.detach().cpu(), centers)
    nearest_dist, nearest = d.min(dim=1)
    near = nearest_dist < radius
    counts = torch.bincount(nearest[near], minlength=centers.shape[0]).float()
    shares = counts / x.shape[0]
    return {
        "modes_covered": int((shares >= min_share).sum()),
        "samples_near_modes": float(near.float().mean()),
        "mode_shares": [round(float(s), 4) for s in shares],
    }


def straightness(path: list[torch.Tensor]) -> dict[str, float]:
    """Straightness error and path-length / displacement ratio of sampled ODE paths.

    The straightness error is the mean squared difference between each step's velocity
    (the step divided by dt) and the straight-line velocity x_end - x_start.
    """
    traj = torch.stack([p.detach().cpu() for p in path])
    steps = traj.shape[0] - 1
    disp = traj[-1] - traj[0]
    velocity = (traj[1:] - traj[:-1]) * steps
    err = float(((velocity - disp[None]) ** 2).sum(dim=2).mean())
    length = (traj[1:] - traj[:-1]).norm(dim=2).sum(dim=0)
    ratio = length / disp.norm(dim=1).clamp(min=1e-8)
    return {"straightness_error": err, "path_length_ratio": float(ratio.mean())}


def frechet_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Frechet distance between Gaussians fitted to the features of two sets."""
    x = a.detach().cpu().double().numpy()
    y = b.detach().cpu().double().numpy()
    mu1, mu2 = x.mean(0), y.mean(0)
    s1 = np.cov(x, rowvar=False)
    s2 = np.cov(y, rowvar=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        covmean = linalg.sqrtm(s1 @ s2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def nearest_real_mse(generated: torch.Tensor, real: torch.Tensor) -> float:
    """Mean over generated samples of the MSE to the closest real example."""
    g = generated.detach().cpu()
    d = torch.cdist(g, real.cpu()) ** 2 / g.shape[1]
    return float(d.min(dim=1).values.mean())


def knn_scores(
    generated: torch.Tensor,
    real: torch.Tensor,
    labels: torch.Tensor,
    reference_quantile: float = 0.95,
) -> dict[str, float | int]:
    """kNN realism and diversity.

    Realism: share of generated samples whose nearest real neighbour is within the
    95th percentile of real-to-real nearest-neighbour distances.
    Diversity: normalized entropy of the digit classes predicted by a 5-NN classifier,
    and the number of classes predicted at least 2% of the time.
    """
    from sklearn.neighbors import KNeighborsClassifier

    g = generated.detach().cpu()
    r = real.cpu()
    rr = torch.cdist(r, r)
    rr.fill_diagonal_(float("inf"))
    threshold = float(torch.quantile(rr.min(dim=1).values, reference_quantile))
    nearest = torch.cdist(g, r).min(dim=1).values
    realism = float((nearest <= threshold).float().mean())
    clf = KNeighborsClassifier(n_neighbors=5).fit(r.numpy(), labels.numpy())
    pred = clf.predict(g.numpy())
    counts = np.bincount(pred, minlength=10) / len(pred)
    nz = counts[counts > 0]
    entropy = float(-(nz * np.log(nz)).sum() / np.log(10))
    return {
        "knn_realism": realism,
        "class_entropy": entropy,
        "classes_covered": int((counts >= 0.02).sum()),
    }
