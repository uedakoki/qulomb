use numpy::{ndarray::Array1, IntoPyArray, PyArray1, PyArrayMethods, ToPyArray};
use pyo3::prelude::*;
use qulomb_core::{
    error::CoreError,
    statevector::{Precision, StateVector, StateVectorParts},
};

#[pyclass]
pub(crate) struct NativeStateVector {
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
        state: StateVector,
        host_device_transfer_seconds: f64,
        kernel_dispatch_count: Option<usize>,
    ) -> Result<Self, CoreError> {
        Ok(Self {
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
