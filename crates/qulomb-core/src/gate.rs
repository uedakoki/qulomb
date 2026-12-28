#[cfg(any(feature = "metal", feature = "cuda", test))]
use std::borrow::Cow;
use std::sync::Arc;

use crate::error::CoreError;
#[cfg(any(feature = "metal", feature = "cuda", test))]
use crate::statevector::try_reserve_vec;

/// Dense 2x2 complex matrix payload for a one-qubit gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SingleQubitMatrix {
    /// Real parts in row-major order.
    pub re: [f32; 4],
    /// Imaginary parts in row-major order.
    pub im: [f32; 4],
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    all(feature = "vulkan", target_os = "linux"),
    kani
))]
impl SingleQubitMatrix {
    /// Row-major complex coefficients in the `CubeCL` scalar argument order.
    pub(crate) const fn kernel_entries(self) -> [f32; 8] {
        let [r00, r01, r10, r11] = self.re;
        let [i00, i01, i10, i11] = self.im;
        [r00, i00, r01, i01, r10, i10, r11, i11]
    }
}

#[cfg(kani)]
#[kani::proof]
fn kernel_entries_preserve_matrix_slots() {
    let re: [u32; 4] = kani::any();
    let im: [u32; 4] = kani::any();
    let index: usize = kani::any();
    kani::assume(index < 4);
    let packed = SingleQubitMatrix {
        re: re.map(f32::from_bits),
        im: im.map(f32::from_bits),
    }
    .kernel_entries();
    assert_eq!(packed[index * 2].to_bits(), re[index]);
    assert_eq!(packed[index * 2 + 1].to_bits(), im[index]);
    kani::cover!(index == 1 && re[index] == 0x8000_0000);
    kani::cover!(index == 2 && im[index] == 0x7fc0_f00d);
}

/// Dense 4x4 complex matrix payload for a two-qubit gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoQubitMatrix {
    /// Real parts in row-major order.
    pub re: [f32; 16],
    /// Imaginary parts in row-major order.
    pub im: [f32; 16],
}

/// Dense 2x2 double-precision complex matrix payload.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SingleQubitMatrixF64 {
    /// Real parts in row-major order.
    pub re: [f64; 4],
    /// Imaginary parts in row-major order.
    pub im: [f64; 4],
}

/// Dense 4x4 double-precision complex matrix payload.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoQubitMatrixF64 {
    /// Real parts in row-major order.
    pub re: [f64; 16],
    /// Imaginary parts in row-major order.
    pub im: [f64; 16],
}

/// Precision retained by a validated user-supplied matrix payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixPrecision {
    /// IEEE-754 single precision payload.
    F32,
    /// IEEE-754 double precision payload.
    F64,
}

/// A non-identity single-qubit Pauli operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pauli {
    /// Pauli-X.
    X,
    /// Pauli-Y.
    Y,
    /// Pauli-Z.
    Z,
}

/// Gate set supported by the formal simulator core.
#[derive(Debug, Clone, PartialEq)]
pub enum Gate {
    /// Mid-circuit measurement of qubits into classical bits.
    Measurement {
        /// Measured qubit indices in little-endian outcome order.
        targets: Vec<usize>,
        /// Classical register destinations corresponding to `targets`.
        cbits: Vec<usize>,
    },
    /// Pauli-X gate on one target qubit.
    X {
        /// Target qubit index.
        target: usize,
    },
    /// Pauli-Y gate on one target qubit.
    Y {
        /// Target qubit index.
        target: usize,
    },
    /// Pauli-Z gate on one target qubit.
    Z {
        /// Target qubit index.
        target: usize,
    },
    /// Hadamard gate on one target qubit.
    H {
        /// Target qubit index.
        target: usize,
    },
    /// Phase gate on one target qubit.
    S {
        /// Target qubit index.
        target: usize,
    },
    /// Adjoint phase gate on one target qubit.
    Sdag {
        /// Target qubit index.
        target: usize,
    },
    /// T gate on one target qubit.
    T {
        /// Target qubit index.
        target: usize,
    },
    /// Adjoint T gate on one target qubit.
    Tdag {
        /// Target qubit index.
        target: usize,
    },
    /// X-axis rotation on one target qubit.
    Rx {
        /// Target qubit index.
        target: usize,
        /// Rotation angle in radians.
        angle: f64,
    },
    /// Y-axis rotation on one target qubit.
    Ry {
        /// Target qubit index.
        target: usize,
        /// Rotation angle in radians.
        angle: f64,
    },
    /// Z-axis rotation on one target qubit.
    Rz {
        /// Target qubit index.
        target: usize,
        /// Rotation angle in radians.
        angle: f64,
    },
    /// QURI Parts phase-exact square-root X gate on one target qubit.
    SqrtX {
        /// Target qubit index.
        target: usize,
    },
    /// Adjoint square-root X gate on one target qubit.
    SqrtXdag {
        /// Target qubit index.
        target: usize,
    },
    /// QURI Parts phase-exact square-root Y gate on one target qubit.
    SqrtY {
        /// Target qubit index.
        target: usize,
    },
    /// Adjoint square-root Y gate on one target qubit.
    SqrtYdag {
        /// Target qubit index.
        target: usize,
    },
    /// Global phase in radians. The execution semantics are `exp(+i * phi)`.
    GlobalPhase {
        /// Phase angle in radians.
        phi: f64,
    },
    /// A tensor product of Pauli operators on the listed targets.
    Pauli {
        /// Target qubit indices.
        targets: Vec<usize>,
        /// Pauli operators corresponding to `targets`.
        paulis: Vec<Pauli>,
    },
    /// A Pauli rotation on the listed targets.
    PauliRotation {
        /// Target qubit indices.
        targets: Vec<usize>,
        /// Pauli operators corresponding to `targets`.
        paulis: Vec<Pauli>,
        /// Rotation angle in radians.
        angle: f64,
    },
    /// A one-qubit matrix applied when every listed control is one.
    MultiControlled {
        /// Control qubit indices.
        controls: Vec<usize>,
        /// Target qubit index.
        target: usize,
        /// Validated one-qubit matrix payload.
        matrix: SingleQubitMatrixF64,
    },
    /// QURI Parts `U1(lambda)` gate on one target qubit.
    U1 {
        /// Target qubit index.
        target: usize,
        /// Lambda parameter in radians.
        lambda: f64,
    },
    /// QURI Parts `U2(phi, lambda)` gate on one target qubit.
    U2 {
        /// Target qubit index.
        target: usize,
        /// Phi parameter in radians.
        phi: f64,
        /// Lambda parameter in radians.
        lambda: f64,
    },
    /// QURI Parts `U3(theta, phi, lambda)` gate on one target qubit.
    U3 {
        /// Target qubit index.
        target: usize,
        /// Theta parameter in radians.
        theta: f64,
        /// Phi parameter in radians.
        phi: f64,
        /// Lambda parameter in radians.
        lambda: f64,
    },
    /// Controlled-X gate from one control to one target qubit.
    Cnot {
        /// Control qubit index.
        control: usize,
        /// Target qubit index.
        target: usize,
    },
    /// Controlled-Z gate from one control to one target qubit.
    Cz {
        /// Control qubit index.
        control: usize,
        /// Target qubit index.
        target: usize,
    },
    /// Swap two target qubits.
    Swap {
        /// First target qubit index.
        target1: usize,
        /// Second target qubit index.
        target2: usize,
    },
    /// Three-qubit controlled-controlled-X gate.
    Toffoli {
        /// First control qubit index as supplied by the circuit.
        control1: usize,
        /// Second control qubit index as supplied by the circuit.
        control2: usize,
        /// Target qubit index.
        target: usize,
    },
    /// User-supplied arbitrary-arity unitary matrix.
    UnitaryMatrix(ValidatedUnitary),
}

/// An arbitrary-arity matrix whose shape and unitarity have been validated.
///
/// Instances can only be created with [`ValidatedUnitary::new`]. Its payload is
/// deliberately private so a circuit cannot contain an unchecked matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedUnitary {
    payload: Arc<ValidatedUnitaryPayload>,
}

#[derive(Debug, PartialEq)]
struct ValidatedUnitaryPayload {
    targets: Vec<usize>,
    matrix: ValidatedUnitaryMatrix,
}

#[derive(Debug, PartialEq)]
enum ValidatedUnitaryMatrix {
    F32 { re: Vec<f32>, im: Vec<f32> },
    F64 { re: Vec<f64>, im: Vec<f64> },
}

#[cfg(any(feature = "metal", feature = "cuda", test))]
type F32UnitaryParts<'a> = (Cow<'a, [f32]>, Cow<'a, [f32]>);

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    all(feature = "vulkan", target_os = "linux"),
    test
))]
fn checked_unitary_coefficient(value: f64) -> Result<f32, CoreError> {
    let narrowed = value as f32;
    if !narrowed.is_finite() {
        return Err(CoreError::InvalidInput(
            "unitary_matrix f64 payload is outside f32 range",
        ));
    }
    Ok(narrowed)
}

#[cfg(any(feature = "metal", feature = "cuda", test))]
fn narrow_unitary_plane(values: &[f64]) -> Result<Vec<f32>, CoreError> {
    let mut narrowed = try_reserve_vec(values.len())?;
    for &value in values {
        narrowed.push(checked_unitary_coefficient(value)?);
    }
    Ok(narrowed)
}

impl ValidatedUnitary {
    /// Validate and retain a row-major arbitrary-arity unitary matrix.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidUnitaryMatrix`] when the target arity or
    /// matrix shape is invalid, targets repeat, values are non-finite, or
    /// the matrix is not unitary within `atol=1e-5` and `rtol=1e-5`.
    pub fn new(targets: Vec<usize>, re: Vec<f32>, im: Vec<f32>) -> Result<Self, CoreError> {
        let dim = validate_unitary_shape_and_targets(&targets, &re, &im)?;
        if re.iter().chain(&im).any(|value| !value.is_finite()) {
            return Err(CoreError::InvalidUnitaryMatrix(
                "unitary_matrix values must be finite",
            ));
        }
        validate_unitary_f32(&re, &im, dim)?;
        Ok(Self {
            payload: Arc::new(ValidatedUnitaryPayload {
                targets,
                matrix: ValidatedUnitaryMatrix::F32 { re, im },
            }),
        })
    }

    /// Validate and retain a row-major double-precision arbitrary-arity unitary matrix.
    ///
    /// The precision is retained in the circuit IR; conversion to single precision is
    /// performed only by an explicit single-precision matrix accessor.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidUnitaryMatrix`] when the target arity or matrix shape is
    /// invalid, targets repeat, values are non-finite, or the matrix is not unitary within
    /// `atol=1e-5` and `rtol=1e-5`.
    pub fn new_f64(targets: Vec<usize>, re: Vec<f64>, im: Vec<f64>) -> Result<Self, CoreError> {
        let dim = validate_unitary_shape_and_targets(&targets, &re, &im)?;
        if re.iter().chain(&im).any(|value| !value.is_finite()) {
            return Err(CoreError::InvalidUnitaryMatrix(
                "unitary_matrix values must be finite",
            ));
        }
        validate_unitary_f64(&re, &im, dim)?;
        Ok(Self {
            payload: Arc::new(ValidatedUnitaryPayload {
                targets,
                matrix: ValidatedUnitaryMatrix::F64 { re, im },
            }),
        })
    }

    /// Return the ordered target indices, least significant first.
    #[must_use]
    pub fn targets(&self) -> &[usize] {
        &self.payload.targets
    }

    /// Iterate over the original row-major coefficients without narrowing.
    pub fn coefficients(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        let narrow = self.f32_parts().into_iter().flat_map(|(re, im)| {
            re.iter()
                .zip(im)
                .map(|(&r, &i)| (f64::from(r), f64::from(i)))
        });
        let wide = self
            .f64_parts()
            .into_iter()
            .flat_map(|(re, im)| re.iter().copied().zip(im.iter().copied()));
        narrow.chain(wide)
    }

    pub(crate) fn f32_parts(&self) -> Option<(&[f32], &[f32])> {
        match &self.payload.matrix {
            ValidatedUnitaryMatrix::F32 { re, im } => Some((re, im)),
            ValidatedUnitaryMatrix::F64 { .. } => None,
        }
    }

    pub(crate) fn f64_parts(&self) -> Option<(&[f64], &[f64])> {
        match &self.payload.matrix {
            ValidatedUnitaryMatrix::F32 { .. } => None,
            ValidatedUnitaryMatrix::F64 { re, im } => Some((re, im)),
        }
    }

    /// Validate execution coefficients without allocating or changing the stored IR.
    #[cfg(any(
        feature = "metal",
        feature = "cuda",
        all(feature = "vulkan", target_os = "linux"),
        test
    ))]
    pub(crate) fn validate_f32_execution_coefficients(&self) -> Result<(), CoreError> {
        if let Some((re, im)) = self.f64_parts() {
            for &value in re.iter().chain(im) {
                checked_unitary_coefficient(value)?;
            }
        }
        Ok(())
    }

    /// Select the original planes or a checked, ordered f32 execution copy.
    #[cfg(any(feature = "metal", feature = "cuda", test))]
    pub(crate) fn f32_execution_parts(&self) -> Result<F32UnitaryParts<'_>, CoreError> {
        match &self.payload.matrix {
            ValidatedUnitaryMatrix::F32 { re, im } => Ok((Cow::Borrowed(re), Cow::Borrowed(im))),
            ValidatedUnitaryMatrix::F64 { re, im } => Ok((
                Cow::Owned(narrow_unitary_plane(re)?),
                Cow::Owned(narrow_unitary_plane(im)?),
            )),
        }
    }

    pub(crate) fn is_strict_diagonal(&self) -> bool {
        let dim = 1usize << self.payload.targets.len();
        match &self.payload.matrix {
            ValidatedUnitaryMatrix::F32 { re, im } => strict_diagonal_parts(re, im, dim),
            ValidatedUnitaryMatrix::F64 { re, im } => strict_diagonal_parts(re, im, dim),
        }
    }

    /// Return the input precision retained by this validated payload.
    #[must_use]
    pub fn precision(&self) -> MatrixPrecision {
        match self.payload.matrix {
            ValidatedUnitaryMatrix::F32 { .. } => MatrixPrecision::F32,
            ValidatedUnitaryMatrix::F64 { .. } => MatrixPrecision::F64,
        }
    }

    fn one_qubit_matrix(&self) -> Option<SingleQubitMatrix> {
        if self.payload.targets.len() != 1 {
            return None;
        }
        match &self.payload.matrix {
            ValidatedUnitaryMatrix::F32 { re, im } => Some(SingleQubitMatrix {
                re: re.as_slice().try_into().ok()?,
                im: im.as_slice().try_into().ok()?,
            }),
            ValidatedUnitaryMatrix::F64 { re, im } => Some(SingleQubitMatrix {
                re: <&[f64] as TryInto<[f64; 4]>>::try_into(re.as_slice())
                    .ok()?
                    .map(|value| value as f32),
                im: <&[f64] as TryInto<[f64; 4]>>::try_into(im.as_slice())
                    .ok()?
                    .map(|value| value as f32),
            }),
        }
    }

    fn one_qubit_matrix_f64(&self) -> Option<SingleQubitMatrixF64> {
        if self.payload.targets.len() != 1 {
            return None;
        }
        match &self.payload.matrix {
            ValidatedUnitaryMatrix::F32 { re, im } => Some(SingleQubitMatrixF64 {
                re: <&[f32] as TryInto<[f32; 4]>>::try_into(re.as_slice())
                    .ok()?
                    .map(f64::from),
                im: <&[f32] as TryInto<[f32; 4]>>::try_into(im.as_slice())
                    .ok()?
                    .map(f64::from),
            }),
            ValidatedUnitaryMatrix::F64 { re, im } => Some(SingleQubitMatrixF64 {
                re: re.as_slice().try_into().ok()?,
                im: im.as_slice().try_into().ok()?,
            }),
        }
    }

    fn two_qubit_matrix(&self) -> Option<TwoQubitMatrix> {
        if self.payload.targets.len() != 2 {
            return None;
        }
        match &self.payload.matrix {
            ValidatedUnitaryMatrix::F32 { re, im } => Some(TwoQubitMatrix {
                re: re.as_slice().try_into().ok()?,
                im: im.as_slice().try_into().ok()?,
            }),
            ValidatedUnitaryMatrix::F64 { re, im } => Some(TwoQubitMatrix {
                re: <&[f64] as TryInto<[f64; 16]>>::try_into(re.as_slice())
                    .ok()?
                    .map(|value| value as f32),
                im: <&[f64] as TryInto<[f64; 16]>>::try_into(im.as_slice())
                    .ok()?
                    .map(|value| value as f32),
            }),
        }
    }

    fn two_qubit_matrix_f64(&self) -> Option<TwoQubitMatrixF64> {
        if self.payload.targets.len() != 2 {
            return None;
        }
        match &self.payload.matrix {
            ValidatedUnitaryMatrix::F32 { re, im } => Some(TwoQubitMatrixF64 {
                re: <&[f32] as TryInto<[f32; 16]>>::try_into(re.as_slice())
                    .ok()?
                    .map(f64::from),
                im: <&[f32] as TryInto<[f32; 16]>>::try_into(im.as_slice())
                    .ok()?
                    .map(f64::from),
            }),
            ValidatedUnitaryMatrix::F64 { re, im } => Some(TwoQubitMatrixF64 {
                re: re.as_slice().try_into().ok()?,
                im: im.as_slice().try_into().ok()?,
            }),
        }
    }
}

fn strict_diagonal_parts<T: PartialEq + Default>(re: &[T], im: &[T], dim: usize) -> bool {
    (0..dim).all(|row| {
        (0..dim).all(|column| {
            row == column
                || (re[row * dim + column] == T::default()
                    && im[row * dim + column] == T::default())
        })
    })
}

fn validate_unitary_shape_and_targets<T>(
    targets: &[usize],
    re: &[T],
    im: &[T],
) -> Result<usize, CoreError> {
    if targets.is_empty() {
        return Err(CoreError::InvalidUnitaryMatrix(
            "unitary_matrix requires at least one target",
        ));
    }
    for (index, target) in targets.iter().enumerate() {
        if targets[..index].contains(target) {
            return Err(CoreError::InvalidUnitaryMatrix(if targets.len() == 2 {
                "unitary_matrix targets must differ"
            } else {
                "unitary_matrix targets must be unique"
            }));
        }
    }
    if targets.len() >= usize::BITS as usize {
        return Err(CoreError::InvalidUnitaryMatrix(
            "unitary_matrix target arity is too large",
        ));
    }
    let dim = 1usize
        .checked_shl(targets.len() as u32)
        .ok_or(CoreError::InvalidUnitaryMatrix(
            "unitary_matrix target arity is too large",
        ))?;
    let expected_len = dim.checked_mul(dim).ok_or(CoreError::InvalidUnitaryMatrix(
        "unitary_matrix shape size overflow",
    ))?;
    if re.len() != expected_len || im.len() != expected_len {
        return Err(CoreError::InvalidUnitaryMatrix(
            "unitary_matrix shape must be dim x dim where dim=2**targets.len()",
        ));
    }
    Ok(dim)
}

fn validate_unitary_f32(re: &[f32], im: &[f32], dim: usize) -> Result<(), CoreError> {
    const ATOL: f32 = 1e-5;
    const RTOL: f32 = 1e-5;
    for lhs_col in 0..dim {
        for rhs_col in 0..dim {
            let mut acc_re = 0.0;
            let mut acc_im = 0.0;
            for row in 0..dim {
                let lhs = row * dim + lhs_col;
                let rhs = row * dim + rhs_col;
                acc_re += re[lhs] * re[rhs] + im[lhs] * im[rhs];
                acc_im += re[lhs] * im[rhs] - im[lhs] * re[rhs];
            }
            let expected = if lhs_col == rhs_col { 1.0 } else { 0.0 };
            let tolerance = ATOL + RTOL * expected;
            if (acc_re - expected).abs() > tolerance || acc_im.abs() > ATOL {
                return Err(CoreError::InvalidUnitaryMatrix(
                    "unitary_matrix must be unitary within atol=1e-5 rtol=1e-5",
                ));
            }
        }
    }
    Ok(())
}

fn validate_unitary_f64(re: &[f64], im: &[f64], dim: usize) -> Result<(), CoreError> {
    const ATOL: f64 = 1e-5;
    const RTOL: f64 = 1e-5;
    for lhs_col in 0..dim {
        for rhs_col in 0..dim {
            let mut acc_re = 0.0;
            let mut acc_im = 0.0;
            for row in 0..dim {
                let lhs = row * dim + lhs_col;
                let rhs = row * dim + rhs_col;
                acc_re += re[lhs] * re[rhs] + im[lhs] * im[rhs];
                acc_im += re[lhs] * im[rhs] - im[lhs] * re[rhs];
            }
            let expected = if lhs_col == rhs_col { 1.0 } else { 0.0 };
            if (acc_re - expected).abs() > ATOL + RTOL * expected || acc_im.abs() > ATOL {
                return Err(CoreError::InvalidUnitaryMatrix(
                    "unitary_matrix must be unitary within atol=1e-5 rtol=1e-5",
                ));
            }
        }
    }
    Ok(())
}

// A finite binary64 radian parameter may be larger than f32 or lose its
// phase when rounded to f32. Narrow the trigonometric results, not the angle.
pub(crate) fn sin_cos_to_f32(angle: f64) -> (f32, f32) {
    let (sine, cosine) = angle.sin_cos();
    (sine as f32, cosine as f32)
}

fn phase_product((sin_a, cos_a): (f64, f64), (sin_b, cos_b): (f64, f64)) -> (f64, f64) {
    (sin_a * cos_b + cos_a * sin_b, cos_a * cos_b - sin_a * sin_b)
}

#[cfg(kani)]
#[kani::proof]
fn composing_bounded_phase_components_cannot_overflow() {
    let [sin_a, cos_a, sin_b, cos_b]: [f64; 4] = kani::any();
    kani::assume(sin_a.abs() <= 1.0 && cos_a.abs() <= 1.0);
    kani::assume(sin_b.abs() <= 1.0 && cos_b.abs() <= 1.0);
    let (sine, cosine) = phase_product((sin_a, cos_a), (sin_b, cos_b));
    assert!(sine.abs() <= 2.0 && cosine.abs() <= 2.0);
    assert!((sine as f32).is_finite() && (cosine as f32).is_finite());
    kani::cover!(sine == 2.0);
    kani::cover!(cosine == -2.0);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(5)]
fn scalar_angle_matrices_have_finite_components() {
    let target: usize = kani::any();
    let [theta, phi, lambda]: [f64; 3] = kani::any();
    kani::assume(theta.is_finite() && phi.is_finite() && lambda.is_finite());
    let gate = match kani::any::<u8>() % 6 {
        0 => Gate::Rx {
            target,
            angle: theta,
        },
        1 => Gate::Ry {
            target,
            angle: theta,
        },
        2 => Gate::Rz {
            target,
            angle: theta,
        },
        3 => Gate::U1 { target, lambda },
        4 => Gate::U2 {
            target,
            phi,
            lambda,
        },
        _ => Gate::U3 {
            target,
            theta,
            phi,
            lambda,
        },
    };
    assert!(
        matches!(gate.single_qubit_matrix_f64(), Some((q, m)) if q == target &&
        m.re.into_iter().chain(m.im).all(f64::is_finite))
    );
    assert!(
        matches!(gate.single_qubit_matrix(), Some((q, m)) if q == target &&
        m.re.into_iter().chain(m.im).all(f32::is_finite))
    );
    kani::cover!(theta == f64::MAX && matches!(gate, Gate::Rx { .. }));
    kani::cover!(phi == f64::MAX && lambda == f64::MAX && matches!(gate, Gate::U3 { .. }));
}

impl Gate {
    /// Construct a global phase gate with a finite radian angle.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidGateParameter`] when `phi` is not finite.
    pub fn global_phase(phi: f64) -> Result<Self, CoreError> {
        if !phi.is_finite() {
            return Err(CoreError::InvalidGateParameter("global_phase phi"));
        }
        Ok(Self::GlobalPhase { phi })
    }

    /// Construct a tensor-product Pauli gate.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidInput`] when targets and Paulis are empty, have different
    /// lengths, or contain duplicate targets.
    pub fn pauli(targets: Vec<usize>, paulis: Vec<Pauli>) -> Result<Self, CoreError> {
        validate_pauli_payload(&targets, &paulis)?;
        Ok(Self::Pauli { targets, paulis })
    }

    /// Construct a Pauli rotation with a finite radian angle.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidInput`] when targets and Paulis are empty, have different
    /// lengths, or contain duplicate targets, or [`CoreError::InvalidGateParameter`] when
    /// `angle` is not finite.
    pub fn pauli_rotation(
        targets: Vec<usize>,
        paulis: Vec<Pauli>,
        angle: f64,
    ) -> Result<Self, CoreError> {
        validate_pauli_payload(&targets, &paulis)?;
        if !angle.is_finite() {
            return Err(CoreError::InvalidGateParameter("pauli_rotation angle"));
        }
        Ok(Self::PauliRotation {
            targets,
            paulis,
            angle,
        })
    }

    /// Construct a variable all-ones multi-controlled one-qubit operation.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidInput`] when controls are empty, contain duplicates, or
    /// overlap the target, or [`CoreError::InvalidUnitaryMatrix`] when `matrix` contains
    /// non-finite values or is not unitary.
    pub fn multi_controlled(
        controls: Vec<usize>,
        target: usize,
        matrix: SingleQubitMatrixF64,
    ) -> Result<Self, CoreError> {
        if controls.is_empty() {
            return Err(CoreError::InvalidInput(
                "multi_controlled requires at least one control",
            ));
        }
        for (index, control) in controls.iter().enumerate() {
            if controls[..index].contains(control) {
                return Err(CoreError::InvalidInput(
                    "multi_controlled controls must be unique",
                ));
            }
            if *control == target {
                return Err(CoreError::InvalidInput(
                    "multi_controlled controls and target must be distinct",
                ));
            }
        }
        validate_multi_controlled_matrix(&matrix)?;
        Ok(Self::MultiControlled {
            controls,
            target,
            matrix,
        })
    }

    /// Create a gate from a validated arbitrary-arity matrix payload.
    ///
    /// # Errors
    ///
    /// Returns the validation error from [`ValidatedUnitary::new`].
    pub fn unitary_matrix(
        targets: Vec<usize>,
        re: Vec<f32>,
        im: Vec<f32>,
    ) -> Result<Self, CoreError> {
        Ok(Self::UnitaryMatrix(ValidatedUnitary::new(targets, re, im)?))
    }

    /// Create a gate from a validated double-precision arbitrary-arity matrix payload.
    ///
    /// # Errors
    ///
    /// Returns the validation error from [`ValidatedUnitary::new_f64`].
    pub fn unitary_matrix_f64(
        targets: Vec<usize>,
        re: Vec<f64>,
        im: Vec<f64>,
    ) -> Result<Self, CoreError> {
        Ok(Self::UnitaryMatrix(ValidatedUnitary::new_f64(
            targets, re, im,
        )?))
    }

    /// Return the target and f32 standard matrix for one-qubit gates.
    ///
    /// Named gate angles are evaluated in f64 before narrowing the matrix.
    #[must_use]
    pub fn single_qubit_matrix(&self) -> Option<(usize, SingleQubitMatrix)> {
        if let Self::UnitaryMatrix(unitary) = self {
            return unitary
                .one_qubit_matrix()
                .map(|matrix| (unitary.targets()[0], matrix));
        }
        self.single_qubit_matrix_f64().map(|(target, matrix)| {
            (
                target,
                SingleQubitMatrix {
                    re: matrix.re.map(|value| value as f32),
                    im: matrix.im.map(|value| value as f32),
                },
            )
        })
    }

    /// Return the target qubit and double-precision standard matrix for one-qubit gates.
    #[must_use]
    pub fn single_qubit_matrix_f64(&self) -> Option<(usize, SingleQubitMatrixF64)> {
        if let Self::UnitaryMatrix(unitary) = self {
            return unitary
                .one_qubit_matrix_f64()
                .map(|matrix| (unitary.targets()[0], matrix));
        }
        let h = std::f64::consts::FRAC_1_SQRT_2;
        match self {
            Self::X { target } => Some((
                *target,
                SingleQubitMatrixF64 {
                    re: [0.0, 1.0, 1.0, 0.0],
                    im: [0.0; 4],
                },
            )),
            Self::Y { target } => Some((
                *target,
                SingleQubitMatrixF64 {
                    re: [0.0; 4],
                    im: [0.0, -1.0, 1.0, 0.0],
                },
            )),
            Self::Z { target } => Some((
                *target,
                SingleQubitMatrixF64 {
                    re: [1.0, 0.0, 0.0, -1.0],
                    im: [0.0; 4],
                },
            )),
            Self::H { target } => Some((
                *target,
                SingleQubitMatrixF64 {
                    re: [h, h, h, -h],
                    im: [0.0; 4],
                },
            )),
            Self::S { target } => Some((
                *target,
                SingleQubitMatrixF64 {
                    re: [1.0, 0.0, 0.0, 0.0],
                    im: [0.0, 0.0, 0.0, 1.0],
                },
            )),
            Self::Sdag { target } => Some((
                *target,
                SingleQubitMatrixF64 {
                    re: [1.0, 0.0, 0.0, 0.0],
                    im: [0.0, 0.0, 0.0, -1.0],
                },
            )),
            Self::T { target } => Some((
                *target,
                SingleQubitMatrixF64 {
                    re: [1.0, 0.0, 0.0, h],
                    im: [0.0, 0.0, 0.0, h],
                },
            )),
            Self::Tdag { target } => Some((
                *target,
                SingleQubitMatrixF64 {
                    re: [1.0, 0.0, 0.0, h],
                    im: [0.0, 0.0, 0.0, -h],
                },
            )),
            Self::Rx { target, angle } => {
                let (s, c) = (*angle * 0.5).sin_cos();
                Some((
                    *target,
                    SingleQubitMatrixF64 {
                        re: [c, 0.0, 0.0, c],
                        im: [0.0, -s, -s, 0.0],
                    },
                ))
            }
            Self::Ry { target, angle } => {
                let (s, c) = (*angle * 0.5).sin_cos();
                Some((
                    *target,
                    SingleQubitMatrixF64 {
                        re: [c, -s, s, c],
                        im: [0.0; 4],
                    },
                ))
            }
            Self::Rz { target, angle } => {
                let half = *angle * 0.5;
                let (s0, c0) = (-half).sin_cos();
                let (s1, c1) = half.sin_cos();
                Some((
                    *target,
                    SingleQubitMatrixF64 {
                        re: [c0, 0.0, 0.0, c1],
                        im: [s0, 0.0, 0.0, s1],
                    },
                ))
            }
            Self::SqrtX { target } => Some((
                *target,
                SingleQubitMatrixF64 {
                    re: [0.5, 0.5, 0.5, 0.5],
                    im: [0.5, -0.5, -0.5, 0.5],
                },
            )),
            Self::SqrtXdag { target } => Some((
                *target,
                SingleQubitMatrixF64 {
                    re: [0.5, 0.5, 0.5, 0.5],
                    im: [-0.5, 0.5, 0.5, -0.5],
                },
            )),
            Self::SqrtY { target } => Some((
                *target,
                SingleQubitMatrixF64 {
                    re: [0.5, -0.5, 0.5, 0.5],
                    im: [0.5, -0.5, 0.5, 0.5],
                },
            )),
            Self::SqrtYdag { target } => Some((
                *target,
                SingleQubitMatrixF64 {
                    re: [0.5, 0.5, -0.5, 0.5],
                    im: [-0.5, -0.5, 0.5, -0.5],
                },
            )),
            Self::U1 { target, lambda } => {
                let (s, c) = lambda.sin_cos();
                Some((
                    *target,
                    SingleQubitMatrixF64 {
                        re: [1.0, 0.0, 0.0, c],
                        im: [0.0, 0.0, 0.0, s],
                    },
                ))
            }
            Self::U2 {
                target,
                phi,
                lambda,
            } => {
                let (lambda_s, lambda_c) = lambda.sin_cos();
                let (phi_s, phi_c) = phi.sin_cos();
                let (sum_s, sum_c) = phase_product((phi_s, phi_c), (lambda_s, lambda_c));
                Some((
                    *target,
                    SingleQubitMatrixF64 {
                        re: [h, -h * lambda_c, h * phi_c, h * sum_c],
                        im: [0.0, -h * lambda_s, h * phi_s, h * sum_s],
                    },
                ))
            }
            Self::U3 {
                target,
                theta,
                phi,
                lambda,
            } => {
                let (theta_s, theta_c) = (*theta * 0.5).sin_cos();
                let (lambda_s, lambda_c) = lambda.sin_cos();
                let (phi_s, phi_c) = phi.sin_cos();
                let (sum_s, sum_c) = phase_product((phi_s, phi_c), (lambda_s, lambda_c));
                Some((
                    *target,
                    SingleQubitMatrixF64 {
                        re: [
                            theta_c,
                            -lambda_c * theta_s,
                            phi_c * theta_s,
                            sum_c * theta_c,
                        ],
                        im: [0.0, -lambda_s * theta_s, phi_s * theta_s, sum_s * theta_c],
                    },
                ))
            }
            Self::UnitaryMatrix(_)
            | Self::GlobalPhase { .. }
            | Self::Pauli { .. }
            | Self::PauliRotation { .. }
            | Self::MultiControlled { .. }
            | Self::Measurement { .. } => None,
            Self::Cnot { .. } | Self::Cz { .. } | Self::Swap { .. } | Self::Toffoli { .. } => None,
        }
    }

    /// Return the target qubits and matrix for two-qubit unitary gates.
    #[must_use]
    pub fn two_qubit_matrix(&self) -> Option<([usize; 2], TwoQubitMatrix)> {
        match self {
            Self::UnitaryMatrix(unitary) => unitary
                .two_qubit_matrix()
                .map(|matrix| ([unitary.targets()[0], unitary.targets()[1]], matrix)),
            _ => None,
        }
    }

    /// Return target qubits and a double-precision matrix for two-qubit unitary gates.
    #[must_use]
    pub fn two_qubit_matrix_f64(&self) -> Option<([usize; 2], TwoQubitMatrixF64)> {
        match self {
            Self::UnitaryMatrix(unitary) => unitary
                .two_qubit_matrix_f64()
                .map(|matrix| ([unitary.targets()[0], unitary.targets()[1]], matrix)),
            _ => None,
        }
    }
}

fn validate_pauli_payload(targets: &[usize], paulis: &[Pauli]) -> Result<(), CoreError> {
    if targets.is_empty() {
        return Err(CoreError::InvalidInput(
            "pauli gates require at least one target",
        ));
    }
    if targets.len() != paulis.len() {
        return Err(CoreError::InvalidInput(
            "pauli targets and paulis must have equal length",
        ));
    }
    for (index, target) in targets.iter().enumerate() {
        if targets[..index].contains(target) {
            return Err(CoreError::InvalidInput("pauli targets must be unique"));
        }
    }
    Ok(())
}

pub(crate) fn validate_multi_controlled_matrix(
    matrix: &SingleQubitMatrixF64,
) -> Result<(), CoreError> {
    if matrix
        .re
        .iter()
        .chain(&matrix.im)
        .any(|value| !value.is_finite())
    {
        return Err(CoreError::InvalidUnitaryMatrix(
            "multi_controlled matrix values must be finite",
        ));
    }
    validate_unitary_f64(&matrix.re, &matrix.im, 2)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{Gate, MatrixPrecision, Pauli, SingleQubitMatrixF64, ValidatedUnitary};
    use crate::circuit::CircuitBuilder;
    use crate::error::{CoreError, CoreErrorCode};

    #[test]
    fn f32_unitary_execution_preserves_owned_planes_without_changing_storage(
    ) -> Result<(), CoreError> {
        use std::borrow::Cow;

        let re = vec![0.6, 0.0, 0.0, 0.6];
        let im = vec![0.0, 0.8, 0.8, 0.0];
        let wide = ValidatedUnitary::new_f64(vec![2], re.clone(), im.clone())?;
        let narrow = ValidatedUnitary::new(
            vec![2],
            vec![0.6_f32, 0.0, 0.0, 0.6],
            vec![0.0_f32, 0.8, 0.8, 0.0],
        )?;

        wide.validate_f32_execution_coefficients()?;
        narrow.validate_f32_execution_coefficients()?;
        let selected = wide.f32_execution_parts()?;
        assert!(matches!(&selected, (Cow::Owned(_), Cow::Owned(_))));
        let borrowed = narrow.f32_execution_parts()?;
        assert!(matches!(&borrowed, (Cow::Borrowed(_), Cow::Borrowed(_))));
        let Some((original_re, original_im)) = narrow.f32_parts() else {
            panic!("expected the original f32 planes");
        };
        assert!(std::ptr::eq(borrowed.0.as_ref(), original_re));
        assert!(std::ptr::eq(borrowed.1.as_ref(), original_im));
        assert_eq!(selected, borrowed);
        assert_eq!(wide.f64_parts(), Some((re.as_slice(), im.as_slice())));
        assert_eq!(wide.precision(), MatrixPrecision::F64);
        assert_eq!(wide.targets(), &[2]);
        Ok(())
    }

    #[test]
    fn f32_unitary_coefficient_checks_the_rounded_value_not_the_source_magnitude(
    ) -> Result<(), CoreError> {
        use super::checked_unitary_coefficient;

        let max = f64::from(f32::MAX);
        let above_max = f64::from_bits(max.to_bits() + 1);
        assert_eq!(checked_unitary_coefficient(above_max)?, f32::MAX);
        assert_eq!(checked_unitary_coefficient(-above_max)?, -f32::MAX);
        for value in [f64::MAX, -f64::MAX, f64::INFINITY, f64::NAN] {
            let Err(error) = checked_unitary_coefficient(value) else {
                panic!("expected an invalid coefficient for {value}");
            };
            assert_eq!(error.code(), CoreErrorCode::InvalidInput);
        }
        Ok(())
    }

    #[test]
    fn validated_unitary_rejects_invalid_payloads_before_gate_construction() {
        let cases = [
            (
                vec![],
                vec![],
                vec![],
                "unitary_matrix requires at least one target",
            ),
            (
                vec![0, 0],
                vec![0.0; 16],
                vec![0.0; 16],
                "unitary_matrix targets must differ",
            ),
            (
                vec![0],
                vec![0.0; 16],
                vec![0.0; 16],
                "unitary_matrix shape must be dim x dim where dim=2**targets.len()",
            ),
            (
                vec![0],
                vec![1.0, 0.0, 0.0, f32::NAN],
                vec![0.0; 4],
                "unitary_matrix values must be finite",
            ),
            (
                vec![0],
                vec![1.0, 1.0, 0.0, 1.0],
                vec![0.0; 4],
                "unitary_matrix must be unitary within atol=1e-5 rtol=1e-5",
            ),
        ];

        for (targets, re, im, expected) in cases {
            let error = match ValidatedUnitary::new(targets, re, im) {
                Err(error) => error,
                Ok(_) => panic!("expected invalid unitary: {expected}"),
            };
            assert_eq!(error.code(), CoreErrorCode::InvalidInput);
            assert_eq!(error, CoreError::InvalidUnitaryMatrix(expected));
        }
    }

    #[test]
    fn validated_unitary_preserves_target_order_for_gate_accessors() {
        let gate = match Gate::unitary_matrix(
            vec![1, 0],
            vec![
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            vec![0.0; 16],
        ) {
            Ok(gate) => gate,
            Err(error) => panic!("swap matrix must be unitary: {error:?}"),
        };

        assert_eq!(
            gate.two_qubit_matrix().map(|(targets, _)| targets),
            Some([1, 0])
        );
    }

    #[test]
    fn custom_unitary_clone_and_replay_share_the_validated_payload() {
        let gate = match Gate::unitary_matrix(vec![0], vec![0.0, 1.0, 1.0, 0.0], vec![0.0; 4]) {
            Ok(gate) => gate,
            Err(error) => panic!("Pauli-X matrix must be unitary: {error:?}"),
        };
        let mut builder = match CircuitBuilder::new(1) {
            Ok(builder) => builder,
            Err(error) => panic!("one-qubit circuit must be valid: {error:?}"),
        };
        assert!(builder.push(gate.clone()).is_ok());
        let circuit = match builder.build() {
            Ok(circuit) => circuit,
            Err(error) => panic!("snapshot must succeed: {error:?}"),
        };
        let mut replay_builder = match CircuitBuilder::new(1) {
            Ok(builder) => builder,
            Err(error) => panic!("one-qubit circuit must be valid: {error:?}"),
        };
        assert!(replay_builder.push(circuit.gates()[0].clone()).is_ok());
        let replayed_circuit = match replay_builder.build() {
            Ok(circuit) => circuit,
            Err(error) => panic!("snapshot must succeed: {error:?}"),
        };
        let replayed = replayed_circuit.gates()[0].clone();

        let (Gate::UnitaryMatrix(original), Gate::UnitaryMatrix(replayed)) = (&gate, &replayed)
        else {
            panic!("custom unitary gate kind must be preserved");
        };
        assert!(Arc::ptr_eq(&original.payload, &replayed.payload));
    }

    #[test]
    fn f64_unitary_payload_is_retained_until_explicit_f32_lowering() {
        let angle = std::f64::consts::PI / 7.0;
        let gate = match Gate::unitary_matrix_f64(
            vec![0],
            vec![1.0, 0.0, 0.0, angle.cos()],
            vec![0.0, 0.0, 0.0, angle.sin()],
        ) {
            Ok(gate) => gate,
            Err(error) => panic!("phase matrix must be unitary: {error:?}"),
        };

        let Gate::UnitaryMatrix(unitary) = &gate else {
            panic!("gate kind must be preserved");
        };
        assert_eq!(unitary.precision(), MatrixPrecision::F64);
        let Some((_, matrix_f64)) = gate.single_qubit_matrix_f64() else {
            panic!("one-qubit matrix");
        };
        let Some((_, matrix_f32)) = gate.single_qubit_matrix() else {
            panic!("one-qubit matrix");
        };
        assert_eq!(matrix_f64.re[3], angle.cos());
        assert_eq!(matrix_f64.im[3], angle.sin());
        assert_eq!(matrix_f32.re[3], angle.cos() as f32);
        assert_eq!(matrix_f32.im[3], angle.sin() as f32);
    }

    #[test]
    fn f64_scalar_parameters_are_retained_until_explicit_f32_lowering() {
        let angle = 2.1;
        let gate = Gate::Rx { target: 0, angle };
        let Some((_, matrix_f64)) = gate.single_qubit_matrix_f64() else {
            panic!("rotation matrix");
        };
        let Some((_, matrix_f32)) = gate.single_qubit_matrix() else {
            panic!("rotation matrix");
        };

        assert_eq!(matrix_f64.re[0], (angle * 0.5).cos());
        assert_eq!(matrix_f32.re[0], matrix_f64.re[0] as f32);
        assert_eq!(matrix_f32.im[1], matrix_f64.im[1] as f32);
    }

    #[test]
    fn extension_gate_constructors_validate_payloads() {
        let global_phase = match Gate::global_phase(0.25) {
            Ok(gate) => gate,
            Err(error) => panic!("finite global phase: {error}"),
        };
        assert!(matches!(
            global_phase,
            Gate::GlobalPhase { phi } if phi == 0.25
        ));
        let pauli = match Gate::pauli(vec![0, 2], vec![Pauli::X, Pauli::Z]) {
            Ok(gate) => gate,
            Err(error) => panic!("valid Pauli payload: {error}"),
        };
        assert_eq!(
            pauli,
            Gate::Pauli {
                targets: vec![0, 2],
                paulis: vec![Pauli::X, Pauli::Z],
            }
        );
        for (targets, paulis) in [
            (vec![], vec![]),
            (vec![0], vec![]),
            (vec![0, 0], vec![Pauli::X, Pauli::Y]),
        ] {
            assert!(Gate::pauli(targets, paulis).is_err());
        }
        assert!(Gate::pauli_rotation(vec![0], vec![Pauli::X], f64::NAN).is_err());

        let matrix = SingleQubitMatrixF64 {
            re: [0.0, 1.0, 1.0, 0.0],
            im: [0.0; 4],
        };
        assert!(Gate::multi_controlled(vec![0], 1, matrix).is_ok());
        assert!(Gate::multi_controlled(vec![], 1, matrix).is_err());
        assert!(Gate::multi_controlled(vec![0, 0], 1, matrix).is_err());
        assert!(Gate::multi_controlled(vec![0], 0, matrix).is_err());
        assert!(Gate::multi_controlled(
            vec![0],
            1,
            SingleQubitMatrixF64 {
                re: [f64::NAN, 0.0, 0.0, 1.0],
                im: [0.0; 4],
            }
        )
        .is_err());
    }

    #[test]
    fn validated_unitary_accepts_three_qubit_identity() {
        let dim = 8;
        let mut re = vec![0.0; dim * dim];
        let im = vec![0.0; dim * dim];
        for index in 0..dim {
            re[index * dim + index] = 1.0;
        }
        let unitary = match ValidatedUnitary::new(vec![0, 1, 2], re, im) {
            Ok(unitary) => unitary,
            Err(error) => panic!("arbitrary-arity identity is unitary: {error}"),
        };
        assert_eq!(unitary.targets(), &[0, 1, 2]);
    }

    #[test]
    fn validated_unitary_reports_three_qubit_non_unitarity() {
        let dim = 8;
        let re = vec![0.0; dim * dim];
        let im = vec![0.0; dim * dim];
        let error = match ValidatedUnitary::new(vec![0, 1, 2], re, im) {
            Ok(_) => panic!("zero matrix is not unitary"),
            Err(error) => error,
        };
        assert_eq!(
            error,
            crate::error::CoreError::InvalidUnitaryMatrix(
                "unitary_matrix must be unitary within atol=1e-5 rtol=1e-5"
            )
        );
    }
}
