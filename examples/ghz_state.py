"""Build and simulate a three-qubit GHZ state with the Qulomb Python API."""

from qulomb import Circuit, CircuitBuilder, Device, Precision, Simulator, StateVector


def main() -> None:
    """Run a three-qubit GHZ circuit and print the resulting state."""
    circuit: Circuit = CircuitBuilder(3).h(0).cnot(0, 1).cnot(1, 2).build()
    state: StateVector = Simulator(device=Device.CPU, precision=Precision.F32).run(circuit)

    print("GHZ state circuit: H(0), CNOT(0, 1), CNOT(1, 2)")
    print(f"norm: {state.norm():.6f}")
    print("amplitudes:")
    for basis, amplitude in enumerate(state.to_numpy()):
        print(f"  |{basis:03b}>: {amplitude.real:+.6f}{amplitude.imag:+.6f}j")

    print("probabilities:")
    for basis, probability in enumerate(state.probabilities()):
        print(f"  |{basis:03b}>: {probability:.6f}")


if __name__ == "__main__":
    main()
