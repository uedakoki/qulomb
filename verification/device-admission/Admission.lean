import Std

namespace DeviceAdmission

inductive Device where
  | cpu | metal | cuda | vulkan
  deriving DecidableEq, Repr

inductive Precision where
  | f32 | f64
  deriving DecidableEq, Repr

inductive Target where
  | linux | macos | other
  deriving DecidableEq, Repr

structure Build where
  metal : Bool
  cuda : Bool
  vulkan : Bool
  target : Target
  deriving DecidableEq

inductive Rejection where
  | unknownDevice | unsupportedCapability | deviceUnavailable
  | invalidInput | resource | execution
  deriving DecidableEq, Repr

/-- Deciding that a request can reach a backend does not create a context. -/
def admitted (b : Build) (forceMetal forceCuda : Bool) :
    Device → Precision → Except Rejection (Device × Precision)
  | .cpu, p => .ok (.cpu, p)
  | .metal, .f64 => .error .unsupportedCapability
  | .metal, .f32 =>
    if b.metal && b.target == .macos && !forceMetal then .ok (.metal, .f32)
    else .error .deviceUnavailable
  | .cuda, p =>
    if !b.cuda then .error .unknownDevice
    else if b.target != .linux then .error .unsupportedCapability
    else if forceCuda then .error .deviceUnavailable
    else .ok (.cuda, p)
  | .vulkan, p =>
    if !b.vulkan then .error .unknownDevice
    else if b.target != .linux then .error .unsupportedCapability
    else .ok (.vulkan, p)

theorem admitted_identity (b : Build) (fm fc : Bool) (d got : Device) (p q : Precision)
    (h : admitted b fm fc d p = .ok (got, q)) : got = d ∧ q = p := by
  cases d <;> cases p <;> simp [admitted] at h <;>
    repeat' first | split at h | contradiction | simp_all

theorem cuda_feature_off (b : Build) (fm fc : Bool) (p : Precision) (off : b.cuda = false) :
    admitted b fm fc .cuda p = .error .unknownDevice := by simp [admitted, off]

theorem cuda_target_before_force (b : Build) (fm : Bool)
    (on : b.cuda = true) (target : b.target ≠ .linux) :
    admitted b fm true .cuda .f32 = .error .unsupportedCapability := by
  cases ht : b.target <;> simp_all [admitted]

theorem rejected_metal_f64 (b : Build) (fm fc : Bool) :
    admitted b fm fc .metal .f64 = .error .unsupportedCapability := rfl

theorem vulkan_feature_off (b : Build) (fm fc : Bool) (p : Precision)
    (off : b.vulkan = false) :
    admitted b fm fc .vulkan p = .error .unknownDevice := by simp [admitted, off]

/-- Runtime observations for an admitted CUDA or Vulkan request.
    The enabled feature refers to the logical device, not the physical adapter. -/
structure GpuChecks where
  inputValid : Bool
  operationSupported : Bool
  staticFits : Bool
  contextAvailable : Bool
  compilerSupported : Bool
  arithmeticAndBuffer : Bool
  shaderFloat64Enabled : Bool
  deviceFits : Bool

def validateGpu (c : GpuChecks) (d : Device) (p : Precision) : Except Rejection Unit :=
  if !c.inputValid then .error .invalidInput
  else if !c.operationSupported then .error .unsupportedCapability
  else if !c.staticFits then .error .resource
  else if !c.contextAvailable then .error .deviceUnavailable
  else if !c.compilerSupported || !c.arithmeticAndBuffer ||
      (d == .vulkan && p == .f64 && !c.shaderFloat64Enabled) then .error .unsupportedCapability
  else if !c.deviceFits then .error .resource
  else .ok ()

theorem vulkan_f32_independent (c : GpuChecks) :
    validateGpu { c with shaderFloat64Enabled := false } .vulkan .f32 =
      validateGpu { c with shaderFloat64Enabled := true } .vulkan .f32 := rfl

theorem vulkan_f64_requires_enabled (c : GpuChecks)
    (ok : validateGpu c .vulkan .f64 = .ok ()) : c.shaderFloat64Enabled = true := by
  cases h : c.shaderFloat64Enabled <;> simp [validateGpu, h] at ok <;> grind

theorem precision_requires_usage (c : GpuChecks) (d : Device) (p : Precision)
    (ok : validateGpu c d p = .ok ()) : c.arithmeticAndBuffer = true := by
  cases h : c.arithmeticAndBuffer <;> simp [validateGpu, h] at ok <;> grind

inductive RuntimeStage where
  | preContext | launch | synchronization | readback
  deriving DecidableEq

def failureAfterDispatch : RuntimeStage → Rejection
  | .preContext => .deviceUnavailable
  | _ => .execution

/-- Deployment diagnostics are separate; use only observed runtime stages. -/
def run (entry : Except Rejection (Device × Precision))
    (validate : Device → Precision → Except Rejection Unit)
    (execute : Device → Precision → Except RuntimeStage α) : Except Rejection α :=
  match entry with
  | .error error => .error error
  | .ok (d, p) =>
    match validate d p with
    | .error error => .error error
    | .ok () =>
      match execute d p with
      | .ok value => .ok value
      | .error stage => .error (failureAfterDispatch stage)

theorem admitted_runs_only_selected (b : Build) (fm fc : Bool) (d d' : Device) (p p' : Precision)
    (v : Device → Precision → Except Rejection Unit)
    (execute : Device → Precision → Except RuntimeStage α)
    (h : admitted b fm fc d p = .ok (d', p')) (valid : v d p = .ok ()) :
    run (admitted b fm fc d p) v execute =
    match execute d p with
    | .ok value => .ok value
    | .error stage => .error (failureAfterDispatch stage) := by
  obtain ⟨rfl, rfl⟩ := admitted_identity b fm fc d d' p p' h
  simp [run, h, valid]

theorem rejected_entry_is_first (r : Rejection)
    (validate : Device → Precision → Except Rejection Unit)
    (execute : Device → Precision → Except RuntimeStage α) :
    run (.error r) validate execute = .error r := rfl

theorem rejected_input_is_first (d : Device) (p : Precision) (r : Rejection)
    (validate : Device → Precision → Except Rejection Unit)
    (execute : Device → Precision → Except RuntimeStage α)
    (first : validate d p = .error r) :
    run (.ok (d, p)) validate execute = .error r := by
  simp [run, first]

/-- A lazy adapter that has already determined a result uses no backend. -/
def afterAdapter (pre : Except Rejection (Option α))
    (backend : Unit → Except Rejection α) : Except Rejection α := do
  match ← pre with
  | some result => .ok result
  | none => backend ()

theorem short_circuit (x : α) (backend : Unit → Except Rejection α) :
    afterAdapter (.ok (some x)) backend = .ok x := rfl

theorem adapter_error_first (e : Rejection) (backend : Unit → Except Rejection α) :
    afterAdapter (.error e) backend = .error e := rfl

/-- Public requests after adapter validation and short-circuiting. A batch
    contains the individual requests in input order. -/
inductive Operation where
  | state | probabilities | sample | idealSample | shots
  | density | densitySample | densityIdeal | densityExpectation | trajectory
  | prepared | marginal | pauli | overlap | weightedOverlap | vm
  deriving DecidableEq, Repr

/-- A selected GPU receives this operation with its original precision.
    The caller supplies observations for this operation and the selected device. -/
def dispatch (b : Build) (fc : Bool) (d : Device) (p : Precision)
    (checks : Operation → Device → Precision → GpuChecks)
    (execute : Operation → Device → Precision → Except RuntimeStage α)
    (op : Operation) : Except Rejection α :=
  run (admitted b false fc d p)
    (fun dev prec => validateGpu (checks op dev prec) dev prec) (execute op)

section
variable {b : Build} {fc : Bool} {d : Device} {p : Precision}
  {checks : Operation → Device → Precision → GpuChecks}
  {execute : Operation → Device → Precision → Except RuntimeStage α}

theorem dispatch_success (op : Operation) (x : α)
    (ok : dispatch b fc d p checks execute op = .ok x) :
    admitted b false fc d p = .ok (d, p) ∧
    validateGpu (checks op d p) d p = .ok () ∧ execute op d p = .ok x := by
  unfold dispatch run at ok
  cases h : admitted b false fc d p with
  | error => simp [h] at ok
  | ok pair =>
    obtain ⟨dev, prec⟩ := pair
    obtain ⟨rfl, rfl⟩ := admitted_identity _ _ _ _ _ _ _ h
    simp only [h] at ok
    split at ok <;> simp_all
    split at ok <;> simp_all

theorem dispatch_refused (op : Operation) (r : Rejection)
    (entry : admitted b false fc d p = .ok (d, p))
    (reject : validateGpu (checks op d p) d p = .error r) :
    dispatch b fc d p checks execute op = .error r := by
  simp [dispatch, run, entry, reject]

theorem dispatch_requirements (op : Operation) (x : α)
    (ok : dispatch b fc d p checks execute op = .ok x) :
    let c := checks op d p
    c.operationSupported = true ∧ c.staticFits = true ∧ c.compilerSupported = true ∧
    c.arithmeticAndBuffer = true ∧ c.deviceFits = true ∧
    (d = .vulkan → p = .f64 → c.shaderFloat64Enabled = true) := by
  have valid := (dispatch_success op x ok).2.1
  have enabled : d = .vulkan → p = .f64 → (checks op d p).shaderFloat64Enabled = true := by
    rintro rfl rfl
    exact vulkan_f64_requires_enabled _ valid
  simp only [validateGpu] at valid
  split at valid <;> try contradiction
  split at valid <;> try contradiction
  split at valid <;> try contradiction
  split at valid <;> try contradiction
  split at valid <;> try contradiction
  split at valid <;> try contradiction
  simp_all

/-- The result list has exactly one entry per request in order, and no
    successful entry can be supplied by a different execution route. -/
theorem batch_selected (ops : List Operation) (xs : List α)
    (ok : ops.mapM (dispatch b fc d p checks execute) = Except.ok xs) :
    ops.mapM (fun op => execute op d p) = Except.ok xs := by
  induction ops generalizing xs with
  | nil =>
    change (Except.ok [] : Except Rejection (List α)) = Except.ok xs at ok
    cases ok
    rfl
  | cons op ops ih =>
    rw [List.mapM_cons] at ok
    cases head : dispatch b fc d p checks execute op with
    | error => rw [head] at ok; contradiction
    | ok x =>
      rw [head] at ok
      change (do let rest ← ops.mapM (dispatch b fc d p checks execute)
                 pure (x :: rest)) = Except.ok xs at ok
      cases tail : ops.mapM (dispatch b fc d p checks execute) with
      | error => rw [tail] at ok; contradiction
      | ok rest =>
        rw [tail] at ok
        change (Except.ok (x :: rest) : Except Rejection (List α)) = Except.ok xs at ok
        cases ok
        rw [List.mapM_cons, (dispatch_success op x head).2.2, ih _ tail]
        rfl

end

#print axioms dispatch_success
#print axioms dispatch_refused
#print axioms dispatch_requirements
#print axioms batch_selected

def flag (b : Bool) : String := if b then "1" else "0"

def deviceName : Device → String
  | .cpu => "cpu"
  | .metal => "metal"
  | .cuda => "cuda"
  | .vulkan => "vulkan"

def precisionName : Precision → String
  | .f32 => "f32"
  | .f64 => "f64"

def targetName : Target → String
  | .linux => "linux"
  | .macos => "macos"
  | .other => "other"

def resultName : Except Rejection (Device × Precision) → String
  | .ok (d, p) => s!"{deviceName d}:{precisionName p}"
  | .error .unknownDevice => "unsupported-device"
  | .error .unsupportedCapability => "unsupported-capability"
  | .error .deviceUnavailable => "device-unavailable"
  | .error _ => "not-an-admission-error"

def table : List String := Id.run do
  let mut rows := []
  for target in [Target.linux, .macos, .other] do
    for m in [false, true] do
      for c in [false, true] do
        for v in [false, true] do
          for fm in [false, true] do
            for fc in [false, true] do
              for d in [Device.cpu, .metal, .cuda, .vulkan] do
                for p in [Precision.f32, .f64] do
                  let result := admitted ⟨m, c, v, target⟩ fm fc d p
                  rows := String.intercalate "\t" [targetName target, flag m, flag c, flag v, flag fm, flag fc,
                    deviceName d, precisionName p, resultName result] :: rows
  return rows.reverse

#print axioms admitted_identity
#print axioms vulkan_f64_requires_enabled
#print axioms precision_requires_usage
#print axioms cuda_target_before_force
#print axioms admitted_runs_only_selected
#print axioms adapter_error_first

end DeviceAdmission

def main : IO Unit :=
  DeviceAdmission.table.forM IO.println
