"""Shared backend capability fixtures for the public Python conformance suite."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

import pytest
from qulomb import Device, Precision, Simulator
from qulomb._metal_diagnostics import probe_metal
from qulomb._native import cuda_feature_enabled, vulkan_feature_enabled


@dataclass(frozen=True)
class BackendCapability:
    """One backend/precision row from the active compatibility matrix."""

    name: str
    device: Device
    precision: Precision
    support: Literal["supported", "unsupported"]


# Keep this list aligned with the published backend compatibility matrix.
# Runtime availability is deliberately checked only by the success fixture below;
# it never changes the support classification in this table.
BACKEND_CAPABILITIES = (
    BackendCapability("cpu_f32", Device.CPU, Precision.F32, "supported"),
    BackendCapability("cpu_f64", Device.CPU, Precision.F64, "supported"),
    BackendCapability("metal_f32", Device.METAL, Precision.F32, "supported"),
    BackendCapability("cuda_f32", Device.CUDA, Precision.F32, "supported"),
    BackendCapability("metal_f64", Device.METAL, Precision.F64, "unsupported"),
    BackendCapability("cuda_f64", Device.CUDA, Precision.F64, "supported"),
    BackendCapability("vulkan_f32", Device.VULKAN, Precision.F32, "supported"),
    BackendCapability("vulkan_f64", Device.VULKAN, Precision.F64, "supported"),
)

SUPPORTED_BACKENDS = tuple(
    capability for capability in BACKEND_CAPABILITIES if capability.support == "supported"
)
UNSUPPORTED_BACKENDS = tuple(
    capability for capability in BACKEND_CAPABILITIES if capability.support == "unsupported"
)
NATIVE_SAMPLING_BACKENDS = tuple(
    capability
    for capability in SUPPORTED_BACKENDS
    if capability.device in {Device.CPU, Device.METAL}
)


@pytest.fixture(params=SUPPORTED_BACKENDS, ids=lambda capability: capability.name)
def supported_backend(request: pytest.FixtureRequest) -> BackendCapability:
    """Return one supported backend row without inferring support at runtime."""
    return request.param


@pytest.fixture(params=UNSUPPORTED_BACKENDS, ids=lambda capability: capability.name)
def unsupported_backend(request: pytest.FixtureRequest) -> BackendCapability:
    """Return one statically unsupported backend/precision combination."""
    return request.param


@pytest.fixture(params=NATIVE_SAMPLING_BACKENDS, ids=lambda capability: capability.name)
def sampling_backend(request: pytest.FixtureRequest) -> BackendCapability:
    """Return CPU/Metal rows whose public native sampling is in the contract."""
    return request.param


@pytest.fixture
def backend_simulator(supported_backend: BackendCapability) -> Simulator:
    """Construct a simulator for a supported row, with explicit host skips."""
    if supported_backend.device is Device.METAL:
        diagnostic = probe_metal()
        if not diagnostic.available:
            pytest.skip(
                "Metal success case requires an available host; "
                f"diagnostic status={diagnostic.status}"
            )
    if supported_backend.device is Device.CUDA and not cuda_feature_enabled():
        pytest.skip("CUDA success case requires the feature-enabled CUDA host")
    if supported_backend.device is Device.VULKAN and (
        not vulkan_feature_enabled() or not os.environ.get("QULOMB_VULKAN_ADAPTER")
    ):
        pytest.skip("Vulkan success cases require an explicitly selected adapter")
    return Simulator(
        device=supported_backend.device,
        precision=supported_backend.precision,
    )


@pytest.fixture
def sampling_simulator(sampling_backend: BackendCapability) -> Simulator:
    """Construct a simulator for the shared CPU/Metal sampling cases."""
    if sampling_backend.device is Device.METAL:
        diagnostic = probe_metal()
        if not diagnostic.available:
            pytest.skip(
                "Metal sampling case requires an available host; "
                f"diagnostic status={diagnostic.status}"
            )
    return Simulator(device=sampling_backend.device, precision=sampling_backend.precision)
