"""Typed results shared by GPU diagnostic commands."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CommandResult:
    """Captured subprocess result without shell-level text plumbing."""

    exit_status: int
    output: str


@dataclass(frozen=True)
class CudaHostInventory:
    """Normalized host provenance and the commands that produced it."""

    nvidia_smi: CommandResult
    gpu_query: CommandResult
    nvcc: CommandResult
    host_compiler: CommandResult
    rustc: CommandResult
    cargo: CommandResult
    nix: CommandResult
    gpu: str | None
    gpu_count: int | None
    ordinal: int | None
    compute_capability: str | None
    driver: str | None
    toolkit: str | None
    cuda_compiler: str | None
    compiler: str | None
    rust: str | None
    cargo_version: str | None
    nix_version: str | None

    @property
    def complete(self) -> bool:
        """Whether all required commands and normalized provenance are valid."""
        command_results = (
            self.nvidia_smi,
            self.gpu_query,
            self.nvcc,
            self.host_compiler,
            self.rustc,
            self.cargo,
            self.nix,
        )
        required_values = (
            self.gpu,
            self.gpu_count,
            self.ordinal,
            self.compute_capability,
            self.driver,
            self.toolkit,
            self.cuda_compiler,
            self.compiler,
            self.rust,
            self.cargo_version,
            self.nix_version,
        )
        return all(
            result.exit_status == 0 and bool(result.output.strip()) for result in command_results
        ) and all(
            value is not None and (not isinstance(value, str) or bool(value.strip()))
            for value in required_values
        )


@dataclass(frozen=True)
class MetalStepResult:
    """Outcome of one Metal workflow step, or an explicitly unrun step."""

    exit_status: int | None = None
    output: str = ""
    duration_seconds: int | None = None


@dataclass(frozen=True)
class MetalWorkflowResult:
    """Single source of truth for a canonical Metal workflow run."""

    build: MetalStepResult
    doctor: MetalStepResult
    doctor_status: str
    python_tests: MetalStepResult
    rust_tests: MetalStepResult
    duration_seconds: int

    @property
    def exit_status(self) -> int:
        """Return the first failed step, or zero after every required step passed."""
        for step in (self.build, self.doctor, self.python_tests, self.rust_tests):
            if step.exit_status is not None and step.exit_status != 0:
                return step.exit_status
        return 0 if self.doctor_status == "available" else 1

    def as_json(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return asdict(self) | {"exit_status": self.exit_status}

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> MetalWorkflowResult:
        """Restore a workflow result passed between diagnostic CLI invocations."""
        return cls(
            build=MetalStepResult(**value["build"]),
            doctor=MetalStepResult(**value["doctor"]),
            doctor_status=value["doctor_status"],
            python_tests=MetalStepResult(**value["python_tests"]),
            rust_tests=MetalStepResult(**value["rust_tests"]),
            duration_seconds=value["duration_seconds"],
        )


@dataclass(frozen=True)
class EvidenceResult:
    """Typed diagnostic evidence record and its process exit status."""

    record: dict[str, Any]
    exit_status: int


@dataclass(frozen=True)
class CudaDiagnostic:
    """Single source of truth for a CUDA availability diagnostic."""

    status: str
    cuda_driver_library: str | None = None
    cuda_ptxjit_library: str | None = None
    cuda_nvrtc_library: str | None = None
    cuda_nvrtc_builtins_library: str | None = None
    h_probe_result: str | None = None
    cnot_probe_result: str | None = None
    cuda_probe_error_code: str | None = None
    cuda_probe_error_stage: str | None = None
    cuda_parity_suite_result: str | None = None
    observed: dict[str, str] = field(default_factory=dict)
    raw_output: tuple[str, ...] = ()

    @property
    def available(self) -> bool:
        """Whether this exact host completed the required CUDA probes."""
        return self.status == "available"

    def as_json(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return asdict(self) | {"available": self.available}
