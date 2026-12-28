"""QURI Parts integration surface for Qulomb.

Factories return callables described below; invoke them with QURI circuits or
`CircuitQuantumState` / `QuantumStateVector`, rather than private type aliases.
The [adapter contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts)
owns supported inputs, precision, readback, and lifecycle; the
[generated gate catalog](https://github.com/uedakoki/qulomb/blob/main/docs/quri_gate_compatibility.md)
lists conversion routes. Backend selection is explicit and never falls back
to another device.

Adapter exceptions inherit the core structured attributes: `message`,
`error_code`, `category`, and optional `requested_bytes`, `limit_bytes`,
`capability_code`. See the
[error model](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#selecting-a-backend).
"""

from ._estimator_batch import (
    create_concurrent_parametric_vector_estimator,
    create_concurrent_vector_estimator,
)
from ._types import ShotResult
from .backend import QulombSamplingBackend
from .convert import (
    circuit_from_qulomb,
    compile_circuit,
    convert_circuit,
    convert_gate,
    convert_parametric_circuit,
)
from .density import (
    create_concurrent_density_matrix_sampler,
    create_density_matrix_estimator,
    create_density_matrix_ideal_sampler,
    create_density_matrix_ideal_state_sampler,
    create_density_matrix_sampler,
    create_density_matrix_state_sampler,
    create_general_density_matrix_estimator,
    create_general_density_matrix_ideal_sampler,
    create_general_density_matrix_sampler,
)
from .errors import (
    BackendContractError,
    CircuitConversionError,
    OperatorConversionError,
    SamplerInputError,
    UnsupportedGateError,
    UnsupportedOperatorError,
    UnsupportedStateError,
)
from .estimator import (
    ExactEstimate,
    create_general_vector_estimator,
    create_vector_estimator,
    create_vector_overlap_estimator,
    create_vector_overlap_weighted_sum_estimator,
)
from .operator import PauliOperator, convert_operator
from .parametric import compile_parametric_circuit
from .sampler import (
    create_concurrent_stochastic_vector_sampler,
    create_concurrent_vector_sampler,
    create_concurrent_vector_state_sampler,
    create_general_stochastic_vector_sampler,
    create_general_vector_ideal_sampler,
    create_general_vector_sampler,
    create_shot_runner,
    create_stochastic_vector_sampler,
    create_stochastic_vector_state_sampler,
    create_vector_ideal_sampler,
    create_vector_ideal_state_sampler,
    create_vector_sampler,
    create_vector_state_sampler,
)
from .state import evaluate_state_to_vector, get_marginal_probability, run_circuit

__all__ = [
    "BackendContractError",
    "CircuitConversionError",
    "ExactEstimate",
    "OperatorConversionError",
    "PauliOperator",
    "QulombSamplingBackend",
    "SamplerInputError",
    "ShotResult",
    "UnsupportedGateError",
    "UnsupportedOperatorError",
    "UnsupportedStateError",
    "circuit_from_qulomb",
    "compile_circuit",
    "compile_parametric_circuit",
    "convert_circuit",
    "convert_gate",
    "convert_operator",
    "convert_parametric_circuit",
    "create_concurrent_density_matrix_sampler",
    "create_concurrent_parametric_vector_estimator",
    "create_concurrent_stochastic_vector_sampler",
    "create_concurrent_vector_estimator",
    "create_concurrent_vector_sampler",
    "create_concurrent_vector_state_sampler",
    "create_density_matrix_estimator",
    "create_density_matrix_ideal_sampler",
    "create_density_matrix_ideal_state_sampler",
    "create_density_matrix_sampler",
    "create_density_matrix_state_sampler",
    "create_general_density_matrix_estimator",
    "create_general_density_matrix_ideal_sampler",
    "create_general_density_matrix_sampler",
    "create_general_stochastic_vector_sampler",
    "create_general_vector_estimator",
    "create_general_vector_ideal_sampler",
    "create_general_vector_sampler",
    "create_shot_runner",
    "create_stochastic_vector_sampler",
    "create_stochastic_vector_state_sampler",
    "create_vector_estimator",
    "create_vector_ideal_sampler",
    "create_vector_ideal_state_sampler",
    "create_vector_overlap_estimator",
    "create_vector_overlap_weighted_sum_estimator",
    "create_vector_sampler",
    "create_vector_state_sampler",
    "evaluate_state_to_vector",
    "get_marginal_probability",
    "run_circuit",
]
