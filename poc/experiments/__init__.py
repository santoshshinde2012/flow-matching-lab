"""Registered experiments for this proof of concept. To add one, write a class and list it here."""

from .base import Experiment
from .by_hand import ByHand
from .cfm_vs_ddpm_nfe import CfmVsDdpmNfe
from .digit_generation import DigitGeneration
from .meanflow_shortcut_onestep import MeanflowShortcutOnestep
from .rectified_flow_reflow import RectifiedFlowReflow
from .schedule_and_solvers import ScheduleAndSolvers

ALL_EXPERIMENTS: tuple[type[Experiment], ...] = (
    ByHand,
    CfmVsDdpmNfe,
    RectifiedFlowReflow,
    MeanflowShortcutOnestep,
    ScheduleAndSolvers,
    DigitGeneration,
)

__all__ = ["ALL_EXPERIMENTS", "Experiment"]
