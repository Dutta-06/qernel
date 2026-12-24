from __future__ import annotations

import os
from pathlib import Path

from qernel import core as _core

_core.use_library(os.environ.get("QERNEL_C_LIB") or str(Path(__file__).resolve().parents[1] / "build" / "libqernel.so"))

from qernel.core import (
    LIB,
    METHOD,
    STAGES,
    Check,
    Matrix,
    Opts,
    Rng,
    Sampler,
    effective_block,
    io_block_rows,
    matrix,
    solve_exact,
    trusted,
)

__all__ = [
    "LIB",
    "METHOD",
    "STAGES",
    "Check",
    "Matrix",
    "Opts",
    "Rng",
    "Sampler",
    "effective_block",
    "io_block_rows",
    "matrix",
    "solve_exact",
    "trusted",
]


def _load():
    return _core._load()
