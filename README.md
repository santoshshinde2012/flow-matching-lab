# Flow Matching Lab

**Flow matching, rectified flows and one-step generation from scratch: OT-CFM against DDPM, reflow, shortcut models, timestep schedules and ODE solvers, measured on 2D mixtures and 8x8 digits.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Typed: mypy](https://img.shields.io/badge/typed-mypy-blue.svg)](https://mypy-lang.org/)

## Overview

Flow matching trains a neural velocity field to move samples from noise to data along simple interpolation paths, and generates new samples by integrating that velocity with an ODE solver. Rectified flow straightens these paths by retraining on its own generated pairs (reflow), and shortcut or MeanFlow-style models learn an average velocity so they can generate in one or a few steps.

This repository implements the optimal-transport path, a diffusion path, Euler, midpoint and Heun solvers, DDPM sampling, and trainers for flow matching, reflow and shortcut models. Small 2D problems make the geometry of the paths visible, and the digits experiment checks the same ideas on real images. Every experiment saves its measured output to `results/*.json`, so the numbers below can be inspected and reproduced.

## Key Measured Results

Measured on an Apple M5 Max (18 cores, 36 GB RAM), Python 3.12.13 and PyTorch 2.16.0 (see `results/00_machine.json`). Lower sliced Wasserstein, MMD and Frechet distance are better. NFE is the number of function evaluations per sample.

| Experiment | What was measured | Result |
|---|---|---|
| By hand (`01_by_hand.json`) | Path length ratio of Euler integration from the origin | Independent (crossing) coupling 1.0449; non-crossing coupling 1.0 |
| CFM vs. DDPM (`02_cfm_vs_ddpm_nfe.json`) | 8-Gaussian mixture, sliced Wasserstein at NFE 4 | OT-CFM 0.1555, DDPM 0.5414 |
| CFM vs. DDPM (`02_cfm_vs_ddpm_nfe.json`) | Share of samples near modes at NFE 8 | OT-CFM 0.836, DDPM 0.5245 |
| CFM vs. DDPM (`02_cfm_vs_ddpm_nfe.json`) | Sliced Wasserstein at NFE 64 | OT-CFM 0.1388, DDPM 0.0957 |
| Reflow (`03_rectified_flow_reflow.json`) | Straightness error / path length ratio | 1-rectified flow 1.4457 / 1.826; 2-rectified flow 0.0047 / 1.0065 |
| Reflow (`03_rectified_flow_reflow.json`) | Sliced Wasserstein at NFE 1 | 1-rectified flow 1.2774 (0 of 8 modes), 2-rectified flow 0.1325 (8 of 8 modes) |
| One-step (`04_meanflow_shortcut_onestep.json`) | Sliced Wasserstein at NFE 1 | OT-CFM 1.2774, 2-rectified flow 0.1325, MeanFlow / Shortcut 0.1290 |
| Schedules and solvers (`05_schedule_and_solvers.json`) | Euler, sliced Wasserstein at NFE 2 | Uniform time sampling 0.4017; logit-normal 0.2350 |
| Digits (`06_digit_generation.json`) | Frechet distance at NFE 1 | OT-CFM 9.2845, 2-rectified flow 1.2386, MeanFlow / Shortcut 0.9296 |
| Digits (`06_digit_generation.json`) | Frechet distance at NFE 16 | OT-CFM 0.3149, 2-rectified flow 0.4154, MeanFlow / Shortcut 0.2877; real-split reference 0.3253 |

## Measured Result Snapshots

All charts below were drawn by `python -m poc figures` from the saved measurements in `results/*.json`.

### The machine behind the measurements

![CPU vs Apple GPU timing and recorded machine and library versions](figures/machine.png)

*For 200 training steps of the small flow matching model, the CPU takes 0.21 s and the Apple GPU 0.22 s; versions are recorded in `results/00_machine.json`.*

### The OT path by hand

![OT interpolation path, crossing pairs and Euler paths for two couplings](figures/by_hand_ot_path.png)

*Where two pairs cross, the average velocity points between them and the averaged flow bends: the path length ratio is 1.0449 for the independent coupling and 1.0000 for the non-crossing coupling.*

### OT-CFM vs. DDPM

![Sliced Wasserstein, mode coverage and sampling time for OT-CFM and DDPM by NFE](figures/cfm_vs_ddpm_nfe.png)

*At NFE 4, OT-CFM reaches sliced Wasserstein 0.1555 while DDPM is at 0.5414; at NFE 64, DDPM is lower (0.0957 against 0.1388).*

### Reflow

![Straightness and samples for 1-rectified and 2-rectified flow](figures/rectified_flow_reflow.png)

*Reflow straightens the paths: straightness error falls from 1.4457 to 0.0047, and at NFE 1 sliced Wasserstein falls from 1.2774 to 0.1325.*

### One-step generation

![One-step samples and quality by NFE for OT-CFM, 2-rectified flow and MeanFlow / Shortcut](figures/meanflow_shortcut_onestep.png)

*At NFE 1, sliced Wasserstein is 1.2774 for OT-CFM, 0.1325 for 2-rectified flow and 0.1290 for MeanFlow / Shortcut.*

### Timestep sampling and solvers

![Sliced Wasserstein by NFE for Euler, midpoint and Heun under uniform and logit-normal timesteps](figures/schedule_and_solvers.png)

*With Euler at NFE 2, logit-normal timestep sampling gives sliced Wasserstein 0.2350, against 0.4017 with uniform sampling.*

### Digit generation

![Digit generation metrics and sample grids by NFE](figures/digit_generation.png)

*At NFE 1, the feature-space Frechet distance is 9.2845 for OT-CFM, 1.2386 for 2-rectified flow and 0.9296 for MeanFlow / Shortcut; the real-split reference is 0.3253.*

## Architecture and SOLID Design

| Module | Responsibility |
|---|---|
| `poc/flow/base.py` | Protocols: `VelocityField`, `AverageVelocityField`, `Schedule`, `TimeSampler`, `ODESolver`, `Sampler` |
| `poc/flow/schedules.py` | `OptimalTransportPath`, `VPDiffusionPath`, `UniformTime`, `LogitNormalTime` |
| `poc/flow/solvers.py` | `EulerSolver`, `MidpointSolver`, `HeunSolver`, `FlowSampler`, `AverageVelocitySampler`, `DDPMReverseSampler` |
| `poc/flow/models.py` | Time-conditioned networks: `TimeMLP`, `TwoTimeMLP`, `DigitConvVelocity` and others |
| `poc/flow/trainers.py` | `FlowMatchingTrainer`, `DDPMTrainer`, `ReflowTrainer`, `ShortcutTrainer` |
| `poc/flow/data.py` | `GaussianMixture2D`, `Ring2D` and `DigitSet` (scikit-learn digits) |
| `poc/flow/metrics.py` | Sliced Wasserstein, MMD, mode coverage and digit metrics |
| `poc/experiments/` | `Experiment` base class and one class per experiment; each returns plain data |
| `poc/results.py` | `ResultReader` / `ResultWriter` protocols and the JSON `ResultStore` |
| `poc/environment.py` | Device selection and machine description |
| `poc/figures.py` | Draws charts from saved results only |
| `poc/__main__.py` | Command line that wires the registries, store and figures together |

How the SOLID principles show up:

- **Single responsibility.** Paths, solvers, networks, training, metrics, storage and plotting are separate modules.
- **Open/closed.** A new schedule, solver, model or experiment is a new class registered in one place.
- **Liskov substitution.** Euler, midpoint and Heun solvers share the `ODESolver` protocol and can be swapped at the same NFE budget.
- **Interface segregation.** Each protocol in `poc/flow/base.py` describes one role.
- **Dependency inversion.** Samplers depend on solver and velocity-field protocols rather than concrete networks.

## Quickstart

```bash
git clone https://github.com/santoshshinde2012/flow-matching-lab.git
cd flow-matching-lab
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Requires Python 3.12 or newer. Set `FLOW_DEVICE=cpu` to run on the CPU instead of the Apple GPU.

```bash
python examples/by_hand.py         # the OT path and crossing pairs, worked by hand
python examples/first_model.py     # train OT-CFM and a shortcut model on the 8-Gaussian mixture

python -m poc list                 # list the six experiments
python -m poc run by_hand          # run one experiment and save its results
python -m poc run                  # run every experiment
python -m poc figures              # redraw charts from saved results into figures/
python -m poc all                  # run every experiment and redraw every chart
```

`python -m poc run` and `python -m poc figures` accept `--figures DIR` to write charts to another folder.

## Experiments

| Name | Question |
|---|---|
| `by_hand` | How does the OT path work by hand, and why do crossing pairs bend the average velocity? |
| `cfm_vs_ddpm_nfe` | How do OT-CFM and DDPM compare on the 8-Gaussian mixture as the NFE budget changes? |
| `rectified_flow_reflow` | Does reflow straighten the paths of rectified flow, and does it help at few steps? |
| `meanflow_shortcut_onestep` | Can a self-consistent average-velocity model generate in one step, unlike vanilla OT-CFM? |
| `schedule_and_solvers` | How do timestep sampling and the choice of ODE solver change quality at matched NFE? |
| `digit_generation` | How well do OT-CFM, 2-rectified flow and a shortcut model generate real 8x8 digits? |

## Project Structure

```
flow-matching-lab/
├── examples/
│   ├── by_hand.py
│   └── first_model.py
├── poc/
│   ├── flow/             # base, schedules, solvers, models, trainers, data, metrics
│   ├── experiments/      # one class per experiment
│   ├── environment.py
│   ├── figures.py
│   ├── results.py
│   └── __main__.py       # python -m poc
├── figures/              # measured result charts (PNG)
├── results/              # measured outputs (JSON)
├── tests/
├── pyproject.toml
├── LICENSE
└── README.md
```

## Quality and Testing

```bash
ruff check .     # lint
mypy             # type check poc/, examples/ and tests/ (targets set in pyproject.toml)
pytest           # unit and integration tests
```

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Santosh Shinde.
