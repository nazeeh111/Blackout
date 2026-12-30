"""Blackout. Train on stored measurements and pay only for missing evidence."""

__version__ = "2.0.0"

from .circuits import Circuit
from .deployment import verify_deployment
from .evidence import Archive, Block, Bound, Contrast
from .frames import FrameFamily, Portfolio
from .geometry import Designer, Setting
from .ising import IsingKernel
from .lab import Lab
from .likelihood import TreeLikelihood
from .optimize import Optimizer
from .parity import Parities, ParityLog
from .policy import CHSH, Action, Policy, Task
from .propagation import Change
from .run import Run
from .session import Decision, Request, Trainer
from .shadows import Shadows
from .simulation import Simulator
from .training import CertificateLoss, Update

__all__ = [
    "Run",
    "verify_deployment",
    "FrameFamily",
    "Portfolio",
    "TreeLikelihood",
    "IsingKernel",
    "Circuit",
    "Archive",
    "Block",
    "Bound",
    "Contrast",
    "Policy",
    "Action",
    "Task",
    "CHSH",
    "Designer",
    "Setting",
    "Trainer",
    "Request",
    "Decision",
    "Simulator",
    "Lab",
    "Parities",
    "ParityLog",
    "CertificateLoss",
    "Update",
    "Shadows",
    "Change",
    "Optimizer",
]
