"""Flynnel's scheduler, bound to the Rust directly.

The package mirrors the crate's modules: an item the crate re-exports at
its root sits here (``flynnel.JobPlan``), and every other item sits in the
submodule named for its crate module (``flynnel.sched.plan.kband_for``).
``__binds__`` maps every exported name, dotted from here, to the crate
paths it reaches.

Flynnel's own kernels run on its pool, whose threads never take the GIL. A
kernel holds the GIL while it uses the caller's array, and releases it
during any other work. A Python callable a call takes as a body runs on the
calling thread, under the GIL.
"""

import sys
import types

from . import _flynnel
from ._flynnel import *  # noqa: F401,F403


def _adopt(module, dotted):
    """Make each submodule under ``module`` importable as ``dotted.<name>``."""
    for name, child in vars(module).items():
        if isinstance(child, types.ModuleType) and not name.startswith("_"):
            path = f"{dotted}.{name}"
            child.__name__ = path
            sys.modules[path] = child
            _adopt(child, path)


_adopt(_flynnel, __name__)

__binds__ = _flynnel.__binds__
__version__ = _flynnel.__version__
__all__ = sorted({name.split(".")[0] for name in __binds__})
