"""Typed internal protocols shared across the Python API."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class Device(StrEnum):
    """Execution device identifiers accepted by the native bridge."""

    CPU = "cpu"
    METAL = "metal"
    CUDA = "cuda"
    VULKAN = "vulkan"


class Precision(StrEnum):
    """Statevector precision identifiers accepted by the native bridge."""

    F32 = "f32"
    F64 = "f64"


class InitialStateKind(StrEnum):
    """Initial-state payload variants accepted by the native bridge."""

    ZERO = "zero"
    BASIS = "basis"
    F32_STATEVECTOR = "f32_statevector"
    F64_STATEVECTOR = "f64_statevector"


class MaterializationMethod(StrEnum):
    """Host statevector materialization methods."""

    COPY = "copy"
    VIEW = "view"


@dataclass(frozen=True)
class InitialStateSpec:
    """Normalized initial-state payload for the native simulator bridge."""

    kind: InitialStateKind
    basis_index: int = 0
    statevector: np.ndarray | None = None

    def native_args(self) -> tuple[str, int, np.ndarray | None, np.ndarray | None]:
        """Return the stable string protocol expected by the PyO3 boundary."""
        state32 = self.statevector if self.kind is InitialStateKind.F32_STATEVECTOR else None
        state64 = self.statevector if self.kind is InitialStateKind.F64_STATEVECTOR else None
        return (
            self.kind.value,
            self.basis_index,
            state32,
            state64,
        )
