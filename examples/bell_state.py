"""Build and simulate a Bell state with the Qulomb Python API."""

from qulomb import Circuit, CircuitBuilder, Device, Precision, Simulator, StateVector


def main() -> None:
    """Run a two-qubit Bell state circuit and print the resulting state."""
    circuit: Circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
    state: StateVector = Simulator(device=Device.CPU, precision=Precision.F32).run(circuit)

    print("Bell state circuit: H(0), CNOT(0, 1)")
    print(f"norm: {state.norm():.6f}")
    print("amplitudes:")
    for basis, amplitude in enumerate(state.to_numpy()):
        print(f"  |{basis:02b}>: {amplitude.real:+.6f}{amplitude.imag:+.6f}j")

    print("probabilities:")
    for basis, probability in enumerate(state.probabilities()):
        print(f"  |{basis:02b}>: {probability:.6f}")


if __name__ == "__main__":
    main()
