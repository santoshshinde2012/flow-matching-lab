"""Your first flow matching model.

Run it with: python examples/first_model.py

The data: 8 small Gaussian blobs on a circle in 2D. The model learns a velocity
that moves standard Gaussian noise to those blobs.

We train OT-CFM, and a shortcut model that learns an average velocity.
Then we compare samples from 1 Euler step and from 16 Euler steps.
Nothing is downloaded.
"""

import time

import torch

from poc.environment import device
from poc.flow.data import GaussianMixture2D, noise
from poc.flow.metrics import mode_coverage, sliced_wasserstein
from poc.flow.models import TimeMLP, TwoTimeMLP
from poc.flow.solvers import AverageVelocitySampler, EulerSolver, FlowSampler
from poc.flow.trainers import FlowMatchingTrainer, ShortcutTrainer, TrainConfig

dev = device()
data = GaussianMixture2D()
start = time.perf_counter()

cfm = TimeMLP()
FlowMatchingTrainer(data.sample, 2, dev, TrainConfig(steps=1500)).fit(cfm)
shortcut = TwoTimeMLP()
ShortcutTrainer(data.sample, 2, dev, TrainConfig(steps=1500)).fit(shortcut)

gen = torch.Generator().manual_seed(123)
real = data.sample(2000, gen)
z = noise(2000, 2, gen).to(dev)
print(f"Device: {dev}. Data: 8 Gaussians on a circle.")
for name, sampler in (
    ("OT-CFM", FlowSampler(cfm, EulerSolver())),
    ("Shortcut", AverageVelocitySampler(shortcut)),
):
    for nfe in (1, 16):
        y = sampler.sample(z, nfe)
        cov = mode_coverage(y, data.centers())
        print(
            f"{name:9s} NFE {nfe:2d}: sliced Wasserstein {sliced_wasserstein(y, real):.4f}, "
            f"modes covered {cov['modes_covered']} of 8"
        )
print(f"Total time {time.perf_counter() - start:.1f} s. Reruns can differ slightly.")
