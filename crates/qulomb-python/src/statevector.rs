use numpy::{ndarray::Array1, IntoPyArray, PyArray1, PyArrayMethods, ToPyArray};
use pyo3::prelude::*;
use qulomb_core::{
    device::Device,
    error::CoreError,
    simulator::{validate_interleaved_statevector_f32, validate_interleaved_statevector_f64},
    statevector::{Precision, StateVector, StateVectorParts},
};

#[pyclass]
pub(crate) struct NativeStateVector {
    device: Device,
    storage: HostStateVector,
    host_device_transfer_seconds: f64,
    kernel_dispatch_count: Option<usize>,
}

enum HostStateVector {
    F32(Array1<num_complex::Complex32>),
    F64(Array1<num_complex::Complex64>),
}

#[derive(Default)]
struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    fn add(&mut self, value: f64) {
        let next = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.correction += (self.sum - next) + value;
        } else {
            self.correction += (value - next) + self.sum;
        }
        self.sum = next;
    }

    fn finish(self) -> f64 {
        self.sum + self.correction
    }
}

fn try_reserve_complex<T>(len: usize) -> Result<Vec<T>, CoreError> {
    let requested_bytes =
        len.checked_mul(std::mem::size_of::<T>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "host state length * complex element size",
            })?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes,
            message: error.to_string(),
        })?;
    Ok(values)
}

// For nonnegative f64, the next bit pattern rounds an already rounded result
// outward by one ulp (MSRV 1.85). Do not let a non-finite bound pass.
fn upper(x: f64) -> f64 {
    if x.is_finite() {
        f64::from_bits(x.max(f64::MIN_POSITIVE).to_bits() + 1)
    } else {
        f64::INFINITY
    }
}

fn rescale<T: Copy + Into<f64>>(
    values: &Array1<num_complex::Complex<T>>,
    scale: f64,
    cast: impl Fn(f64) -> T,
    limit_squared: f64,
) -> Result<Array1<num_complex::Complex<T>>, CoreError> {
    let mut distance_squared = 0.0;
    let mut component = |x: T| {
        let original = x.into();
        let y = cast(original * scale);
        let delta = upper((original - y.into()).abs());
        distance_squared = upper(distance_squared + upper(delta * delta));
        y
    };
    let mut output = try_reserve_complex(values.len())?;
    for z in values {
        output.push(num_complex::Complex::new(component(z.re), component(z.im)));
    }
    // Compare the actual rounded components, not merely the proposed scale.
    if distance_squared > f64::from_bits(limit_squared.to_bits() - 1) {
        return Err(reuse_error());
    }
    Ok(Array1::from_vec(output))
}

fn reuse_error() -> CoreError {
    CoreError::BackendExecutionFailed("state cannot be safely reused".to_owned())
}

impl HostStateVector {
    fn try_from_statevector(state: StateVector) -> Result<Self, CoreError> {
        match state.parts() {
            StateVectorParts::F32 { re, im } => {
                let mut values = try_reserve_complex::<num_complex::Complex32>(re.len())?;
                values.extend(
                    re.iter()
                        .zip(im)
                        .map(|(re, im)| num_complex::Complex32::new(*re, *im)),
                );
                Ok(Self::F32(Array1::from_vec(values)))
            }
            StateVectorParts::F64 { re, im } => {
                let mut values = try_reserve_complex::<num_complex::Complex64>(re.len())?;
                values.extend(
                    re.iter()
                        .zip(im)
                        .map(|(re, im)| num_complex::Complex64::new(*re, *im)),
                );
                Ok(Self::F64(Array1::from_vec(values)))
            }
        }
    }

    fn accepted(&self, n_qubits: usize) -> bool {
        match self {
            Self::F32(v) => {
                validate_interleaved_statevector_f32(v.iter().map(|z| (z.re, z.im)), n_qubits)
                    .is_ok()
            }
            Self::F64(v) => {
                validate_interleaved_statevector_f64(v.iter().map(|z| (z.re, z.im)), n_qubits)
                    .is_ok()
            }
        }
    }

    // Only for QURI's reusable output. Never mutate raw storage or a view of it.
    fn repair(&self, n_qubits: usize, device: Device) -> Result<Option<Self>, CoreError> {
        if self.accepted(n_qubits) {
            // Raw CUDA storage has already passed the same SoA mass check
            // on readback that would be applied at re-entry.
            return Ok(None);
        }
        let mass = self.norm();
        if !mass.is_finite() || mass <= 0.0 {
            return Err(reuse_error());
        }
        let scale = 1.0 / mass.sqrt();
        let corrected = match self {
            Self::F32(v) => Self::F32(rescale(v, scale, |x| x as f32, 1e-10)?),
            Self::F64(v) => Self::F64(rescale(v, scale, |x| x, 1e-24)?),
        };
        if !corrected.accepted(n_qubits) {
            return Err(reuse_error());
        }
        match device {
            Device::Cpu | Device::Metal => {}
            #[cfg(feature = "vulkan")]
            Device::Vulkan => {}
            #[cfg(feature = "cuda")]
            Device::Cuda => {
                let Self::F32(v) = &corrected else {
                    return Ok(Some(corrected));
                };
                let components = v.iter().map(|z| z.re).chain(v.iter().map(|z| z.im));
                if !qulomb_core::simulator::cuda_f32_norm_accepted(components) {
                    return Err(reuse_error());
                }
            }
        }
        Ok(Some(corrected))
    }

    fn precision(&self) -> Precision {
        match self {
            Self::F32(_) => Precision::F32,
            Self::F64(_) => Precision::F64,
        }
    }

    fn norm(&self) -> f64 {
        let mut norm = CompensatedSum::default();
        match self {
            Self::F32(amplitudes) => {
                for value in amplitudes {
                    let re = f64::from(value.re);
                    let im = f64::from(value.im);
                    norm.add(re * re + im * im);
                }
            }
            Self::F64(amplitudes) => {
                for value in amplitudes {
                    norm.add(value.re * value.re + value.im * value.im);
                }
            }
        }
        norm.finish()
    }
}

impl NativeStateVector {
    pub(crate) fn try_new(
        device: Device,
        state: StateVector,
        host_device_transfer_seconds: f64,
        kernel_dispatch_count: Option<usize>,
    ) -> Result<Self, CoreError> {
        Ok(Self {
            device,
            storage: HostStateVector::try_from_statevector(state)?,
            host_device_transfer_seconds,
            kernel_dispatch_count,
        })
    }
}

#[pymethods]
impl NativeStateVector {
    fn precision(&self) -> &'static str {
        match self.storage.precision() {
            Precision::F32 => "f32",
            Precision::F64 => "f64",
        }
    }

    fn to_numpy<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.storage {
            HostStateVector::F32(values) => values.to_pyarray(py).into_any(),
            HostStateVector::F64(values) => values.to_pyarray(py).into_any(),
        }
    }

    fn to_reusable_numpy<'py>(
        &self,
        py: Python<'py>,
        n_qubits: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let corrected = py
            .detach(|| self.storage.repair(n_qubits, self.device))
            .map_err(crate::error::to_py_err)?;
        Ok(match corrected {
            None => self.to_numpy(py),
            Some(HostStateVector::F32(values)) => values.into_pyarray(py).into_any(),
            Some(HostStateVector::F64(values)) => values.into_pyarray(py).into_any(),
        })
    }

    fn to_numpy_view<'py>(this: Bound<'py, Self>) -> Bound<'py, PyAny> {
        let this_ref = this.borrow();
        match &this_ref.storage {
            HostStateVector::F32(values) => {
                // SAFETY: storage is immutable after construction and the array keeps `this` alive.
                let array = unsafe { PyArray1::borrow_from_array(values, this.clone().into_any()) };
                array.readwrite().make_nonwriteable();
                array.into_any()
            }
            HostStateVector::F64(values) => {
                // SAFETY: storage is immutable after construction and the array keeps `this` alive.
                let array = unsafe { PyArray1::borrow_from_array(values, this.clone().into_any()) };
                array.readwrite().make_nonwriteable();
                array.into_any()
            }
        }
    }

    fn probabilities<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.storage {
            HostStateVector::F32(amplitudes) => py
                .detach(|| {
                    amplitudes
                        .iter()
                        .map(|value| value.re * value.re + value.im * value.im)
                        .collect::<Vec<_>>()
                })
                .into_pyarray(py)
                .into_any(),
            HostStateVector::F64(amplitudes) => py
                .detach(|| {
                    amplitudes
                        .iter()
                        .map(|value| value.re * value.re + value.im * value.im)
                        .collect::<Vec<_>>()
                })
                .into_pyarray(py)
                .into_any(),
        }
    }

    fn norm(&self, py: Python<'_>) -> f64 {
        py.detach(|| self.storage.norm())
    }

    fn host_device_transfer_seconds(&self) -> f64 {
        self.host_device_transfer_seconds
    }

    fn kernel_dispatch_count(&self) -> Option<usize> {
        self.kernel_dispatch_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64;

    #[test]
    fn host_complex_capacity_errors_remain_typed() {
        let width = std::mem::size_of::<Complex64>();
        assert!(matches!(
            try_reserve_complex::<Complex64>(usize::MAX / width + 1),
            Err(CoreError::ResourceSizeOverflow {
                operation: "host state length * complex element size"
            })
        ));

        // Counts above Vec's signed byte range are rejected before allocation.
        let count = isize::MAX as usize / width + 1;
        assert!(matches!(
            try_reserve_complex::<Complex64>(count),
            Err(CoreError::ResourceAllocationFailed { requested_bytes, .. })
                if requested_bytes == count * width
        ));
    }

    #[test]
    fn reusable_copy_fails_closed() {
        for x in [0.0, f64::NAN, f64::INFINITY, f64::MAX] {
            let state = HostStateVector::F64(Array1::from_vec(vec![
                Complex64::new(x, 0.0),
                Complex64::default(),
            ]));
            assert!(matches!(
                state.repair(1, Device::Cpu),
                Err(CoreError::BackendExecutionFailed(_))
            ));
        }
    }

    #[test]
    fn reusable_guard_checks_total_distance_and_revalidates() {
        // No individual component needs 10⁻¹², yet the L2 correction exceeds it.
        let v = Complex64::new(0.5 + 6e-13, 0.5 + 6e-13);
        let state = HostStateVector::F64(Array1::from_vec(vec![v, v]));
        assert!(matches!(
            state.repair(1, Device::Cpu),
            Err(CoreError::BackendExecutionFailed(_))
        ));
        // Magnitude is repairable, but a malformed shape must not escape.
        let wrong_width =
            HostStateVector::F64(Array1::from_vec(vec![Complex64::new(1.0 + 8e-13, -0.0)]));
        assert!(matches!(
            wrong_width.repair(1, Device::Cpu),
            Err(CoreError::BackendExecutionFailed(_))
        ));
    }
}
