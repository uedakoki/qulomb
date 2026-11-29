import numpy as np
import pytest
from qulomb import CircuitBuilder, InvalidCircuitError, Simulator


@pytest.mark.parametrize("shape", [(2, 8), (8, 2), (1, 16), (16, 1)])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_unitary_matrix_rejects_rectangles_with_correct_element_count(shape, dtype) -> None:
    matrix = np.eye(4, dtype=dtype).reshape(shape)

    with pytest.raises(InvalidCircuitError, match="unitary_matrix shape must be square") as raised:
        CircuitBuilder(2).unitary_matrix((0, 1), matrix)

    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"


@pytest.mark.parametrize("shape", [(), (4,), (2, 2, 1), (3, 3)])
def test_unitary_matrix_rejects_wrong_rank_or_square_dimension(shape) -> None:
    with pytest.raises(InvalidCircuitError, match="unitary_matrix shape must be square") as raised:
        CircuitBuilder(1).unitary_matrix((0,), np.zeros(shape, dtype=np.complex64))

    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"


@pytest.mark.parametrize("arity", [1, 2, 3, 4])
@pytest.mark.parametrize(("dtype", "precision"), [(np.complex64, "f32"), (np.complex128, "f64")])
def test_unitary_matrix_accepts_exact_square_complex_matrices(arity, dtype, precision) -> None:
    dimension = 2**arity
    matrix = np.eye(dimension, dtype=dtype)
    matrix[0, 0] = 1j
    circuit = CircuitBuilder(arity).unitary_matrix(tuple(reversed(range(arity))), matrix).build()

    state = Simulator(device="cpu", precision=precision).run(circuit).to_numpy()
    expected = np.zeros(dimension, dtype=dtype)
    expected[0] = 1j
    np.testing.assert_allclose(state, expected)
