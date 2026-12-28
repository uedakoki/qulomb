mod circuit;
mod error;
mod simulator;
mod statevector;

use pyo3::prelude::*;

use circuit::{
    NativeCircuit, NativeCircuitBuilder, NativeParametricCircuit, NativeParametricCircuitBuilder,
};
use simulator::{NativeDensitySimulator, NativePreparedState, NativeSimulator};
use statevector::NativeStateVector;

#[pyfunction]
fn metal_feature_enabled() -> bool {
    cfg!(feature = "metal")
}

#[pyfunction]
fn cuda_feature_enabled() -> bool {
    cfg!(feature = "cuda")
}

#[pyfunction]
fn vulkan_feature_enabled() -> bool {
    cfg!(feature = "vulkan")
}

#[pyfunction]
fn native_target_os() -> &'static str {
    std::env::consts::OS
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeCircuit>()?;
    module.add_class::<NativeCircuitBuilder>()?;
    module.add_class::<NativeParametricCircuit>()?;
    module.add_class::<NativeParametricCircuitBuilder>()?;
    module.add_class::<NativeSimulator>()?;
    module.add_class::<NativeDensitySimulator>()?;
    module.add_class::<NativePreparedState>()?;
    module.add_class::<NativeStateVector>()?;
    module.add_function(wrap_pyfunction!(metal_feature_enabled, module)?)?;
    module.add_function(wrap_pyfunction!(cuda_feature_enabled, module)?)?;
    module.add_function(wrap_pyfunction!(vulkan_feature_enabled, module)?)?;
    module.add_function(wrap_pyfunction!(native_target_os, module)?)?;
    Ok(())
}
