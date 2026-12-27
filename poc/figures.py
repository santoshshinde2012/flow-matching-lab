"""Charts of this proof of concept, drawn from results/*.json. No measured number is typed here."""

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure

from .results import ResultReader

FigureBuilder = Callable[[ResultReader], Figure]

NAVY, ORANGE, TEAL, GOLD, GREY, PURPLE, PINK = (
    "#0F3F7D",
    "#E8743B",
    "#1B9E8A",
    "#D9A400",
    "#8A94A0",
    "#7B5EA7",
    "#C2417A",
)
INK, MUTED, GRID, AXIS = "#191919", "#5F6B7A", "#E6E9ED", "#C2C8D0"

INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update(
    {
        "font.family": [
            f for f in ("Inter", "Arial", "Helvetica Neue", "DejaVu Sans") if f in INSTALLED
        ],
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2.2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
    }
)

MODEL_COLOR = {
    "OT-CFM": ORANGE,
    "OT-CFM (Euler)": ORANGE,
    "DDPM (ancestral)": NAVY,
    "1-rectified flow": ORANGE,
    "2-rectified flow": TEAL,
    "2-rectified flow (reflow)": TEAL,
    "MeanFlow / Shortcut": PURPLE,
}


def draw_all(
    results: ResultReader, folder: Path, figures: Mapping[str, FigureBuilder] | None = None
) -> Iterator[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    for name, draw in (FIGURES if figures is None else figures).items():
        figure = draw(results)
        path = folder / f"{name}.png"
        figure.savefig(path, dpi=150, facecolor="white")
        plt.close(figure)
        yield path


def _titled(fig: Figure, title: str, note: str, top: float = 0.84) -> Figure:
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.text(0.015, 0.975, title, fontsize=14.5, weight="bold", va="top", color=INK)
    fig.text(0.015, 0.905, note, fontsize=10.5, color=MUTED, va="top")
    return fig


def _scatter(ax: plt.Axes, pts: list[list[float]], color: str, size: float = 7) -> None:
    arr = np.array(pts)
    ax.scatter(arr[:, 0], arr[:, 1], s=size, color=color, alpha=0.75, linewidths=0)
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-3.2, 3.2)
    ax.set_aspect("equal")
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-2, 0, 2])


def _centers(ax: plt.Axes) -> None:
    ang = np.arange(8) * np.pi / 4
    ax.scatter(2 * np.cos(ang), 2 * np.sin(ang), marker="x", s=28, color=INK, linewidths=1.2)


def machine(results: ResultReader) -> Figure:
    m = results.load("00_machine")
    dc = m["device_check"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    labels = ["CPU", "Apple GPU (MPS)"]
    vals = [dc["cpu_seconds"], dc.get("mps_seconds", 0.0)]
    bars = ax.bar(labels, vals, color=[GREY, NAVY], width=0.55)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f} s", ha="center", fontsize=11)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel("Seconds")
    ax.set_title(
        f"{dc['steps']} training steps, batch {dc['batch']}", fontsize=11.5, loc="left"
    )

    ax = axes[1]
    ax.axis("off")
    rows = [
        ("Processor", m["cpu"]),
        ("Memory", f"{m['memory_gb']} GB"),
        ("System", f"{m['os']} {m['os_version']}"),
        ("Python", m["python"]),
        ("PyTorch", m["torch"]),
        ("NumPy", m["numpy"]),
        ("Device used for experiments", m["device"]),
        ("CPU threads", str(m["threads_used"])),
        ("CPU / MPS time ratio", f"{dc['mps_speedup']:.2f}"),
    ]
    for i, (k, v) in enumerate(rows):
        y = 0.95 - i * 0.105
        ax.text(0.02, y, k, fontsize=11.5, color=MUTED, va="center")
        ax.text(0.55, y, str(v), fontsize=11.5, color=INK, va="center", weight="bold")
    ax.set_title("Machine and library versions", fontsize=11.5, loc="left")
    return _titled(
        fig,
        "The machine behind the measurements",
        "Left: time for the same small flow matching training on the CPU and on the Apple GPU. "
        "Right: versions recorded in results/00_machine.json.",
    )


def by_hand_ot_path(results: ResultReader) -> Figure:
    d = results.load("01_by_hand")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6))

    ax = axes[0]
    pts = np.array([r["x_t"] for r in d["interpolation"]])
    ax.plot(pts[:, 0], pts[:, 1], color=NAVY, marker="o", markersize=7)
    for r in d["interpolation"]:
        ax.annotate(
            f"t = {r['t']:g}",
            r["x_t"],
            textcoords="offset points",
            xytext=(0, -18 if r["t"] < 1 else 10),
            ha="center",
            fontsize=9.5,
            color=MUTED,
        )
    u = d["interpolation"][2]["target_velocity"]
    ax.annotate(
        "",
        xy=(pts[2] + np.array(u) * 0.35),
        xytext=pts[2],
        arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 2.2},
    )
    ax.text(0.15, 0.55, f"u = ({u[0]:g}, {u[1]:g})", color=ORANGE, fontsize=10.5)
    ax.scatter(*d["x0"], s=90, color=GREY, zorder=3)
    ax.scatter(*d["x1"], s=90, color=TEAL, zorder=3)
    ax.text(d["x0"][0], d["x0"][1] + 0.25, "x0 noise", ha="center", fontsize=10)
    ax.text(d["x1"][0], d["x1"][1] + 0.25, "x1 data", ha="center", fontsize=10)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    ax.set_title("One OT path: x_t = (1 - t) x0 + t x1", fontsize=11.5, loc="left")

    ax = axes[1]
    for s, t in zip(d["sources"], d["targets"], strict=True):
        ax.plot([s[0], t[0]], [s[1], t[1]], color=GREY, linestyle="--", linewidth=1.4)
    for s, t in ((d["sources"][0], d["targets"][1]), (d["sources"][1], d["targets"][0])):
        ax.plot([s[0], t[0]], [s[1], t[1]], color=TEAL, linewidth=1.8)
    for s in d["sources"]:
        ax.scatter(*s, s=80, color=GREY, zorder=3)
    for t in d["targets"]:
        ax.scatter(*t, s=80, color=NAVY, zorder=3)
    cross = d["crossing_pairs_at_half"]
    ax.scatter(0, 0, s=60, color=INK, zorder=4)
    v0, v1 = cross[0]["velocity"], cross[1]["velocity"]
    avg = d["average_velocity_at_origin_half"]
    for v, c in ((v0, ORANGE), (v1, PINK)):
        ax.annotate(
            "",
            xy=np.array(v) * 0.32,
            xytext=(0, 0),
            arrowprops={"arrowstyle": "-|>", "color": c, "lw": 2},
        )
    ax.annotate(
        "",
        xy=np.array(avg) * 0.32,
        xytext=(0, 0),
        arrowprops={"arrowstyle": "-|>", "color": NAVY, "lw": 3},
    )
    ax.text(
        0.75,
        -2.1,
        f"orange: pair velocity ({v0[0]:g}, {v0[1]:g})\n"
        f"pink: pair velocity ({v1[0]:g}, {v1[1]:g})\n"
        f"navy: average ({avg[0]:g}, {avg[1]:g})",
        fontsize=9.5,
        va="bottom",
        color=INK,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2},
    )
    ax.text(-2.9, 1.75, "grey dashes: crossing pairs\nteal: non-crossing pairs", fontsize=9.5)
    ax.set_xlim(-3, 3.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    ax.set_title("At (0, 0), t = 0.5, two pairs cross", fontsize=11.5, loc="left")

    ax = axes[2]
    ind = np.array(d["euler_independent"]["path"])
    non = np.array(d["euler_non_crossing"]["path"])
    ax.plot(
        ind[:, 0],
        ind[:, 1],
        color=ORANGE,
        marker="o",
        label=f"Independent coupling, ratio {d['euler_independent']['path_length_ratio']:.4f}",
    )
    ax.plot(
        non[:, 0],
        non[:, 1],
        color=TEAL,
        marker="s",
        label=f"Non-crossing coupling, ratio {d['euler_non_crossing']['path_length_ratio']:.4f}",
    )
    for s in d["sources"]:
        ax.scatter(*s, s=70, color=GREY, zorder=3)
    for t in d["targets"]:
        ax.scatter(*t, s=70, color=NAVY, zorder=3)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("4-step Euler from (-2, -1)", fontsize=11.5, loc="left")
    return _titled(
        fig,
        "The OT path by hand, and why crossing pairs bend the flow",
        "Left: one straight path and its constant velocity. Middle: at the crossing point the "
        "average velocity points between the two pairs. Right: the averaged flow bends.",
    )


def cfm_vs_ddpm_nfe(results: ResultReader) -> Figure:
    d = results.load("02_cfm_vs_ddpm_nfe")
    fig = plt.figure(figsize=(16, 8.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1])
    rows = d["rows"]

    def series(model: str, key: str) -> tuple[list[int], list[float]]:
        sel = [r for r in rows if r["model"] == model]
        return [r["nfe"] for r in sel], [r[key] for r in sel]

    for col, (key, title, logy) in enumerate(
        (
            ("sliced_wasserstein", "Sliced Wasserstein (lower is better)", True),
            ("samples_near_modes", "Share of samples near a mode", False),
            ("ms_per_2000", "Milliseconds per 2,000 samples", True),
        )
    ):
        ax = fig.add_subplot(gs[0, col])
        for model in ("OT-CFM (Euler)", "DDPM (ancestral)"):
            x, y = series(model, key)
            ax.plot(x, y, marker="o", color=MODEL_COLOR[model], label=model)
        ax.set_xscale("log", base=2)
        if logy:
            ax.set_yscale("log")
        ax.set_xticks(d["nfes"], [str(n) for n in d["nfes"]])
        ax.set_xlabel("NFE")
        ax.set_title(title, fontsize=11.5, loc="left")
        if col == 0:
            ax.legend(fontsize=9.5, loc="center right")

    ax = fig.add_subplot(gs[0, 3])
    ax.axis("off")
    lines = ["SWD by NFE", "", f"{'NFE':>4}  {'CFM':>7}  {'DDPM':>7}"]
    cfm = {r["nfe"]: r for r in rows if r["model"] == "OT-CFM (Euler)"}
    dd = {r["nfe"]: r for r in rows if r["model"] == "DDPM (ancestral)"}
    for n in d["nfes"]:
        lines.append(
            f"{n:>4}  {cfm[n]['sliced_wasserstein']:>7.4f}  {dd[n]['sliced_wasserstein']:>7.4f}"
        )
    ax.text(0.05, 0.95, "\n".join(lines), family="monospace", fontsize=11, va="top")

    panels = [
        ("OT-CFM (Euler)|1", "OT-CFM, NFE 1"),
        ("OT-CFM (Euler)|4", "OT-CFM, NFE 4"),
        ("DDPM (ancestral)|4", "DDPM, NFE 4"),
        ("DDPM (ancestral)|64", "DDPM, NFE 64"),
    ]
    for i, (key, title) in enumerate(panels):
        ax = fig.add_subplot(gs[1, i])
        model = key.split("|")[0]
        _scatter(ax, d["clouds"][key], MODEL_COLOR[model])
        _centers(ax)
        nfe = int(key.split("|")[1])
        swd = (cfm if "CFM" in model else dd)[nfe]["sliced_wasserstein"]
        ax.set_title(f"{title}, SWD {swd:.4f}", fontsize=11, loc="left")
    return _titled(
        fig,
        "OT-CFM and DDPM on the 8-Gaussian mixture, by number of network evaluations",
        "Top: sliced Wasserstein, share of samples near a mode, and sampling time. "
        "Bottom: generated samples; black crosses mark the 8 mode centers.",
        top=0.88,
    )


def rectified_flow_reflow(results: ResultReader) -> Figure:
    d = results.load("03_rectified_flow_reflow")
    fig = plt.figure(figsize=(16, 8.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1])
    m1, m2 = d["models"]

    ax = fig.add_subplot(gs[0, 0])
    for m in (m1, m2):
        ax.plot(
            [r["nfe"] for r in m["rows"]],
            [r["sliced_wasserstein"] for r in m["rows"]],
            marker="o",
            color=MODEL_COLOR[m["model"]],
            label=m["model"],
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(d["nfes"], [str(n) for n in d["nfes"]])
    ax.set_xlabel("NFE (Euler)")
    ax.set_title("Sliced Wasserstein", fontsize=11.5, loc="left")
    ax.legend(fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(2)
    w = 0.36
    errs = [m1["straightness_error"], m2["straightness_error"]]
    ratios = [m1["path_length_ratio"], m2["path_length_ratio"]]
    b1 = ax.bar(x - w / 2, errs, w, color=ORANGE, label="Straightness error")
    b2 = ax.bar(x + w / 2, ratios, w, color=NAVY, label="Path length / displacement")
    for bars in (b1, b2):
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.03,
                f"{b.get_height():.4f}",
                ha="center",
                fontsize=9.5,
            )
    ax.set_xticks(x, ["1-rectified\nflow", "2-rectified\nflow"])
    ax.set_ylim(0, max(errs + ratios) * 1.35)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_title(f"Straightness over {d['trace_steps']} Euler steps", fontsize=11.5, loc="left")

    for col, m in ((2, m1), (3, m2)):
        ax = fig.add_subplot(gs[0, col])
        for tr in m["trajectories"]:
            arr = np.array(tr)
            ax.plot(arr[:, 0], arr[:, 1], color=MODEL_COLOR[m["model"]], alpha=0.7, lw=1.2)
        ax.scatter(0, 0, s=20, color=GREY)
        _centers(ax)
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
        ax.set_aspect("equal")
        ax.set_title(f"ODE paths: {m['model']}", fontsize=11.5, loc="left")

    panels = [
        (m1, "1", "1-rectified flow, NFE 1"),
        (m2, "1", "2-rectified flow, NFE 1"),
        (m1, "2", "1-rectified flow, NFE 2"),
        (m2, "2", "2-rectified flow, NFE 2"),
    ]
    for i, (m, nfe, title) in enumerate(panels):
        ax = fig.add_subplot(gs[1, i])
        _scatter(ax, m["clouds"][nfe], MODEL_COLOR[m["model"]])
        _centers(ax)
        swd = next(r["sliced_wasserstein"] for r in m["rows"] if r["nfe"] == int(nfe))
        ax.set_title(f"{title}, SWD {swd:.4f}", fontsize=11, loc="left")
    return _titled(
        fig,
        "Reflow straightens rectified flow",
        "1-rectified flow learns from independent noise-data pairs. 2-rectified flow learns from "
        "pairs made by running the first model. Straighter paths need fewer Euler steps.",
        top=0.88,
    )


def meanflow_shortcut_onestep(results: ResultReader) -> Figure:
    d = results.load("04_meanflow_shortcut_onestep")
    fig = plt.figure(figsize=(16, 8.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1])

    for col, (key, title) in enumerate(
        (
            ("sliced_wasserstein", "Sliced Wasserstein (lower is better)"),
            ("mmd", "RBF MMD (lower is better)"),
        )
    ):
        ax = fig.add_subplot(gs[0, col])
        for m in d["models"]:
            ax.plot(
                [r["nfe"] for r in m["rows"]],
                [max(r[key], 1e-5) for r in m["rows"]],
                marker="o",
                color=MODEL_COLOR[m["model"]],
                label=m["model"],
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(d["nfes"], [str(n) for n in d["nfes"]])
        ax.set_xlabel("NFE")
        ax.set_title(title, fontsize=11.5, loc="left")
        if col == 0:
            ax.legend(fontsize=9.5)

    ax = fig.add_subplot(gs[0, 2])
    names = [m["model"] for m in d["models"]]
    vals = [m["rows"][0]["sliced_wasserstein"] for m in d["models"]]
    bars = ax.bar(range(3), vals, color=[MODEL_COLOR[n] for n in names], width=0.6)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", fontsize=10.5)
    ax.set_xticks(range(3), ["OT-CFM", "2-rectified\nflow", "MeanFlow /\nShortcut"])
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_title("Sliced Wasserstein at NFE 1", fontsize=11.5, loc="left")

    for i, m in enumerate(d["models"]):
        ax = fig.add_subplot(gs[1, i])
        _scatter(ax, m["clouds"]["1"], MODEL_COLOR[m["model"]])
        _centers(ax)
        r = m["rows"][0]
        ax.set_title(
            f"{m['model']}, NFE 1: {r['modes_covered']} of 8 modes, "
            f"{r['samples_near_modes']:.3f} near modes",
            fontsize=10.5,
            loc="left",
        )
    return _titled(
        fig,
        "One-step generation: OT-CFM, 2-rectified flow, and MeanFlow / Shortcut",
        "Top: quality against NFE, and the one-step comparison. Bottom: samples from a single "
        "network evaluation; black crosses mark the mode centers.",
        top=0.88,
    )


def schedule_and_solvers(results: ResultReader) -> Figure:
    d = results.load("05_schedule_and_solvers")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    rows = d["rows"]
    solver_color = {"Euler": NAVY, "Midpoint": TEAL, "Heun": ORANGE}

    ax = axes[0]
    dens = np.array(d["logit_normal_density"])
    ax.plot(dens[:, 0], dens[:, 1], color=PURPLE, label="Logit-normal, m = 0, s = 1")
    ax.axhline(1.0, color=GREY, linestyle="--", label="Uniform")
    ax.fill_between(dens[:, 0], dens[:, 1], color=PURPLE, alpha=0.12)
    ax.set_xlabel("Training time t")
    ax.set_ylabel("Density")
    ax.set_ylim(0, max(2.2, float(dens[:, 1].max()) * 1.2))
    ax.legend(fontsize=9.5)
    ax.set_title("Timestep sampling distributions", fontsize=11.5, loc="left")

    for ax, tname in ((axes[1], "uniform"), (axes[2], "logit-normal")):
        for solver, color in solver_color.items():
            sel = [r for r in rows if r["time_sampling"] == tname and r["solver"] == solver]
            ax.plot(
                [r["nfe"] for r in sel],
                [r["sliced_wasserstein"] for r in sel],
                marker="o",
                color=color,
                label=solver,
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(d["nfes"], [str(n) for n in d["nfes"]])
        ax.set_xlabel("NFE (matched)")
        ax.set_ylabel("Sliced Wasserstein")
        ax.legend(fontsize=9.5)
        ax.set_title(f"Trained with {tname} timesteps", fontsize=11.5, loc="left")
    return _titled(
        fig,
        "Timestep sampling and ODE solvers at matched NFE",
        "Midpoint and Heun use two evaluations per step, so at the same NFE they take half as "
        "many steps as Euler. Lower sliced Wasserstein is better.",
    )


def digit_generation(results: ResultReader) -> Figure:
    d = results.load("06_digit_generation")
    fig = plt.figure(figsize=(16, 9.2))
    gs = fig.add_gridspec(
        4, 7, width_ratios=[1.6, 1.6, 0.3, 1, 1, 1, 1], hspace=0.5, wspace=0.35
    )

    ax = fig.add_subplot(gs[0:2, 0])
    for m in d["models"]:
        ax.plot(
            [r["nfe"] for r in m["rows"]],
            [r["frechet_distance"] for r in m["rows"]],
            marker="o",
            color=MODEL_COLOR[m["model"]],
            label=m["model"],
        )
    ref = d["real_split_reference"]["frechet_distance"]
    ax.axhline(ref, color=GREY, linestyle="--", label=f"Real vs real split, {ref:.4f}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(d["nfes"], [str(n) for n in d["nfes"]])
    ax.set_xlabel("NFE")
    ax.set_title("Feature-space Frechet distance", fontsize=11.5, loc="left")
    ax.legend(fontsize=8.5, loc="upper right")

    ax = fig.add_subplot(gs[2:4, 0])
    for m in d["models"]:
        ax.plot(
            [r["nfe"] for r in m["rows"]],
            [r["nearest_real_mse"] for r in m["rows"]],
            marker="o",
            color=MODEL_COLOR[m["model"]],
            label=m["model"],
        )
    ax.axhline(
        d["real_split_reference"]["nearest_real_mse"],
        color=GREY,
        linestyle="--",
        label="Real vs real split",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(d["nfes"], [str(n) for n in d["nfes"]])
    ax.set_xlabel("NFE")
    ax.set_title("Nearest-real-digit MSE", fontsize=11.5, loc="left")
    ax.legend(fontsize=8.5)

    ax = fig.add_subplot(gs[0:2, 1])
    for m in d["models"]:
        ax.plot(
            [r["nfe"] for r in m["rows"]],
            [r["knn_realism"] for r in m["rows"]],
            marker="o",
            color=MODEL_COLOR[m["model"]],
            label=m["model"],
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(d["nfes"], [str(n) for n in d["nfes"]])
    ax.set_ylim(0, 1)
    ax.set_xlabel("NFE")
    ax.set_title("kNN realism", fontsize=11.5, loc="left")

    ax = fig.add_subplot(gs[2:4, 1])
    for m in d["models"]:
        ax.plot(
            [r["nfe"] for r in m["rows"]],
            [r["class_entropy"] for r in m["rows"]],
            marker="o",
            color=MODEL_COLOR[m["model"]],
            label=m["model"],
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(d["nfes"], [str(n) for n in d["nfes"]])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("NFE")
    ax.set_title("kNN class entropy (diversity)", fontsize=11.5, loc="left")

    def show(ax: plt.Axes, imgs: list[list[float]], title: str) -> None:
        grid = np.ones((2 * 9, 4 * 9))
        for k, img in enumerate(imgs[:8]):
            rr, cc = divmod(k, 4)
            grid[rr * 9 : rr * 9 + 8, cc * 9 : cc * 9 + 8] = np.array(img).reshape(8, 8)
        ax.imshow(grid, cmap="gray_r", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    show(fig.add_subplot(gs[0, 3]), d["real_examples"], "Real digits")
    short = {"OT-CFM": "OT-CFM", "2-rectified flow": "2-RF", "MeanFlow / Shortcut": "Shortcut"}
    # columns: real | models at NFE 1 on row 0, then rows for other NFEs
    for i, m in enumerate(d["models"]):
        show(
            fig.add_subplot(gs[0, 4 + i]),
            m["grids"]["1"],
            f"{short[m['model']]}, NFE 1",
        )
    for row, nfe in enumerate(("2", "4", "16"), start=1):
        for i, m in enumerate(d["models"]):
            show(
                fig.add_subplot(gs[row, 4 + i]),
                m["grids"][nfe],
                f"{short[m['model']]}, NFE {nfe}",
            )
    fig.subplots_adjust(top=0.84, bottom=0.07, left=0.05, right=0.985)
    fig.text(
        0.015,
        0.975,
        "Generating real 8x8 handwritten digits",
        fontsize=14.5,
        weight="bold",
        va="top",
        color=INK,
    )
    fig.text(
        0.015,
        0.925,
        "Left: feature-space Frechet distance, nearest-real-digit MSE, kNN realism and class "
        "entropy. Right: real digits, and 8 samples from each model at NFE 1, 2, 4 and 16.",
        fontsize=10.5,
        color=MUTED,
        va="top",
    )
    return fig


FIGURES: dict[str, FigureBuilder] = {
    "machine": machine,
    "by_hand_ot_path": by_hand_ot_path,
    "cfm_vs_ddpm_nfe": cfm_vs_ddpm_nfe,
    "rectified_flow_reflow": rectified_flow_reflow,
    "meanflow_shortcut_onestep": meanflow_shortcut_onestep,
    "schedule_and_solvers": schedule_and_solvers,
    "digit_generation": digit_generation,
}
