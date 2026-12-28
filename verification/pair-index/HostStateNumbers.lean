namespace HostStateNumbers
open ScalarAngle

theorem amplitude_shape (re im : List A) (n : Nat)
    (hr : re.length = 2^n) (hi : im.length = 2^n) :
    (sourceAmp re im).length = 2^n := by
  simp [sourceAmp, List.length_zipWith, hr, hi]

theorem amplitude_index (re im : List A) (i : Nat)
    (hr : i < re.length) (hi : i < im.length) :
    (sourceAmp re im)[i]? = some (re[i], im[i]) := by
  simp [sourceAmp, List.getElem?_zipWith, List.getElem?_eq_getElem hr, List.getElem?_eq_getElem hi]

theorem probability_index (re im : List Rat) (rn : Rat → Rat) (i : Nat)
    (hr : i < re.length) (hi : i < im.length) :
    ((sourceAmp re im).map (sourceProbability rn))[i]? =
      some (sourceProbability rn (re[i], im[i])) := by
  rw [List.getElem?_map, amplitude_index re im i hr hi]
  rfl

-- Each rounding premise can include an absolute error for underflow.
-- No hardware-specific FMA, FTZ or relative-only error is assumed.
theorem probability_error (rn : Rat → Rat) (a b e₁ e₂ e₃ : Rat)
    (h₁ : close (rn (a*a)) (a*a) e₁) (h₂ : close (rn (b*b)) (b*b) e₂)
    (h₃ : close (rn (rn (a*a) + rn (b*b))) (rn (a*a) + rn (b*b)) e₃) :
    close (sourceProbability rn (a,b)) (normSquared (a,b)) (e₁+e₂+e₃) := by
  simp only [sourceProbability, normSquared, close] at *
  grind

-- Any finite f32 dyadic component has a significand below 2^24 and
-- exponent -149..104 in its integer-significand representation. The
-- exact square fits f64's 53 bits and, if nonzero, its normal exponent
-- range. Widening is not permission to assume the following add exact.
theorem f32_square_fits_f64 (m : Nat) (e : Int) (mb : m < 2^24)
    (emin : -149 ≤ e) (emax : e ≤ 104) :
    m*m < 2^48 ∧ -1022 ≤ 2*e ∧ 2*e+47 ≤ 1023 := by
  constructor
  · have h : m*m < (2^24)*(2^24) := Nat.mul_lt_mul_of_le_of_lt (Nat.le_of_lt mb) mb (by decide)
    simpa using h
  · omega

abbrev Job := Bool × Rat

def mass (state : Rat × Rat) : Rat := state.1 + state.2

-- The two magnitude branches' unrounded residual is the same. The
-- implemented branch has two roundings, modeled by sourceNormStep.
theorem exact_residual (sum value next : Rat) (larger : Bool) :
    (if larger then (sum - next) + value else (value - next) + sum) =
      sum + value - next := by
  cases larger <;> simp <;> grind

def step (rn : Rat → Rat) (state : Rat × Rat) (job : Job) : Rat × Rat :=
  sourceNormStep rn state job.1 job.2

def defect (rn : Rat → Rat) (state : Rat × Rat) (job : Job) : Rat :=
  (step rn state job).2 - state.2 - (state.1 + job.2 - (step rn state job).1)

def ledger (rn : Rat → Rat) : Rat × Rat → List Job → Rat
  | _, [] => 0
  | state, job::tail => defect rn state job + ledger rn (step rn state job) tail

private theorem balance (rn : Rat → Rat) (state : Rat × Rat) (job : Job) :
    mass (step rn state job) = mass state + job.2 + defect rn state job := by
  unfold mass defect
  grind

theorem norm_trace (rn : Rat → Rat) (jobs : List Job) (start : Rat × Rat) :
    mass (jobs.foldl (step rn) start) =
      mass start + (jobs.map Prod.snd).sum + ledger rn start jobs := by
  induction jobs generalizing start with
  | nil => simp [ledger, Rat.add_zero]
  | cons job tail ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, ledger, ih, balance]
    grind

theorem norm_finish (rn : Rat → Rat) (jobs : List Job) (start : Rat × Rat)
    (e : Rat) (last : close (rn (mass (jobs.foldl (step rn) start)))
      (mass (jobs.foldl (step rn) start)) e) :
    close (sourceFinish rn (jobs.foldl (step rn) start))
      (mass start + (jobs.map Prod.snd).sum + ledger rn start jobs) e := by
  rw [← norm_trace]
  exact last

/-- Source-linked receipt order, followed by the owning host allocation.
    Each plane result already includes the backend's length, decoding and
    synchronization checks. Allocation can fail, independently of the GPU. -/
def publish (order : List Bool) (backend : Bool → Except E (List A))
    (reserve : Except E Unit) (invalidOrder : E) : Except E (List (A × A)) :=
  match order with
  | [a, b] => do
    let re ← backend a
    let im ← backend b
    let _ ← reserve
    pure (sourceAmp re im)
  | _ => .error invalidOrder

theorem metal_cuda_route_order :
    sourceMetalPlanes = [false, true] ∧ sourceCudaPlanes = [false, true] :=
  ⟨rfl, rfl⟩

theorem materialized_state_at_index (order : List Bool) (correct : order = [false, true])
    (real imag : List A) (n i : Nat) (hr : real.length = 2^n) (hi : imag.length = 2^n)
    (bound : i < 2^n) (bad : E) :
    let state := sourceAmp real imag
    publish order (fun imagPlane => .ok (if imagPlane then imag else real)) (.ok ()) bad =
      .ok state ∧ state.length = 2^n ∧ state[i]? =
        some (real[i]'(hr ▸ bound), imag[i]'(hi ▸ bound)) := by
  subst order
  exact ⟨rfl, amplitude_shape real imag n hr hi,
    amplitude_index real imag i (hr ▸ bound) (hi ▸ bound)⟩

theorem first_plane_error (order : List Bool) (correct : order = [false, true])
    (other : Except E (List A)) (reserve : Except E Unit) (failure bad : E) :
    publish order (fun imagPlane => if imagPlane then other else .error failure) reserve bad =
      .error failure := by subst order; rfl

theorem second_plane_error (order : List Bool) (correct : order = [false, true])
    (real : List A) (reserve : Except E Unit) (failure bad : E) :
    publish order (fun imagPlane => if imagPlane then .error failure else .ok real) reserve bad =
      .error failure := by subst order; rfl

theorem host_reserve_error (order : List Bool) (correct : order = [false, true])
    (real imag : List A) (failure bad : E) :
    publish order (fun imagPlane => .ok (if imagPlane then imag else real)) (.error failure) bad =
      .error failure := by subst order; rfl

/-- Binary32 occupies four bytes per plane. Both planes use this same
    basis index. CUDA copies and decodes these four bytes as LE; Metal's
    borrowed decode additionally requires native alignment. -/
theorem plane_word_extent (n i b : Nat) (index : i < 2^n) (byteno : b < 4) :
    4 * i + b < 4 * 2^n := by omega

end HostStateNumbers
