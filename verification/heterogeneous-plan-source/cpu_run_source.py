"""Bind the complete typed CPU launch, including both error boundaries."""

from lower_gpu_density import extract

_CPU_RUN = """fn run<F: Amplitude>(
    circuit: &Circuit,
    re: &mut [F],
    im: &mut [F],
    lowered: Option<&[LoweredOperation]>,
) -> Result<(), CoreError> {
    if circuit.gates().is_empty() {
        return Ok(());
    }
    resident(re, im, |client, re, im, len| {
        use crate::simulator::runtime::{catch_stage, LifecycleStage};

        catch_stage("cpu", LifecycleStage::Launch, || {
            client
                .exclusive(|| launch_state::<F>(client, re, im, len, circuit, lowered))
                .map_err(|error| error.to_string())
        })?
    })
}"""


def matches_cpu_run(kernels: str) -> bool:
    """Check the exact function so the backend string and error propagation stay intact."""
    return extract(kernels, "run") == _CPU_RUN
