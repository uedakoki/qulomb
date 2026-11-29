"""Public Qulomb Python API.

Build an immutable `Circuit` with `CircuitBuilder`, execute it with an explicit
`Simulator` device, and obtain host amplitudes through `StateVector`.
See the [Python API contract](https://github.com/uedakoki/qulomb/blob/main/docs/api_reference.md)
for validation, precision, classical shots, and result ownership.

All public exceptions expose `message`, `error_code`, and `category`, plus
`requested_bytes`, `limit_bytes`, and `capability_code` (each `None` when absent).
Use these attributes to classify failures; human-readable messages may change.
The [error model](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#selecting-a-backend)
defines invalid / unsupported / resource / device / runtime precedence and codes.
"""

from ._protocols import Device, Precision
from .circuit import Circuit, CircuitBuilder
from .errors import (
    DeviceUnavailableError,
    ExecutionError,
    InvalidCircuitError,
    UnsupportedCapabilityError,
    UnsupportedDeviceError,
)
from .simulator import Simulator
from .statevector import StateVector

__all__ = [
    "Circuit",
    "CircuitBuilder",
    "Device",
    "DeviceUnavailableError",
    "ExecutionError",
    "InvalidCircuitError",
    "Precision",
    "Simulator",
    "StateVector",
    "UnsupportedCapabilityError",
    "UnsupportedDeviceError",
]
