import CpuInput
import CpuPublished
import CpuConsumers

namespace DistributionImage
open Aeneas.Std CpuWrites CpuGateBoundary CpuPayload DistributionCpuOwner
open CpuReturnReentry AcceptedBranches
variable {E F N P : Type} {G : Nat → Type} {n : Nat}

def storage : Precision → CpuRaw.Precision
  | .f32 => .f32
  | .f64 => .f64

-- No caller-supplied post-state. The rejected call retains both original lists.
theorem wrong_storage (ctx : Context E) (q : Request) (wrong : storage q.precision ≠ ctx.precision)
    (e : E) (gs : Slice (Operand q.width)) (ops : Option (Slice (Operand.Op q.width)))
    (host : Nat → Except E Unit) (width : Nat) (translate : E → F) :
    let s := banks (input (decoded q))
    let actual := Closure.run ctx (storage q.precision) e s gs ops
    actual = some (.Err e,s) ∧
    actual.map (Closure.published host width translate) = some (.error (translate e)) :=
  Closure.mismatch_first ctx _ wrong e _ gs ops host width translate

theorem frozen_call (q : Request) (single : q.precision = .f32)
    (rows : CpuContinuation.Rows) (checked : DistributionArray.Frozen q.width rows q.planes) :
    let xs := (DistributionArray.ownedRows q.planes).map (decodeRow .f32)
    ∀ i : Fin (2^q.width), xs[i.val]? =
      some (some (input (decoded q) (i,false),input (decoded q) (i,true))) := by
  intro xs i
  simp only [decoded,single,input]
  exact (checked_input rows q.planes checked).2.2 i

-- These are alternative uses of a single returned pair. No prepared
-- registration is required for the sampling route.
theorem prepared (q : Request) (k : Runtime P E N) (owner : Plan q)
    (commands : {u : Request} → Plan u → List (G u.width))
    (step : (u : Request) → State u.width → G u.width → Except E (State u.width))
    {host : Nat → Except E Unit} {width : Nat} {translate : E → F}
    {actual : Option (Closure.Returned E)}
    {raw : core.result.Result Unit E × State q.width}
    (same : Connected host width translate actual
      (execute (step q) (commands owner) (decoded q)) raw) :
    (readBack (n := q.width) actual).map (Except.map (retained q.precision)) =
      some ((bindOwner k commands step).execute owner) := by
  rw [same.2.1]; rfl

theorem measured (b : StandardInput) (cpu : DistributionCpu.Device StandardInput E)
    (commands : (u : StandardInput) → List (G u.val.width))
    (step : (u : StandardInput) → State u.val.width → G u.val.width → Except E (State u.val.width))
    {host : Nat → Except E Unit} {width : Nat} {translate : E → F}
    {actual : Option (Closure.Returned E)}
    {raw : core.result.Result Unit E × State b.val.width}
    (same : Connected host width translate actual
      (execute (step b) (commands b) (decoded b.val)) raw) :
    (readBack (n := b.val.width) actual).map (Except.map grid) =
      some ((terminal cpu commands step).execute b) := by
  rw [same.2.1]; rfl

open GateLoop.simulator.cpu.sequence in
theorem direct_users (ctx : Context E) (b : StandardInput)
    (precision : storage b.val.precision = ctx.precision)
    (gates : (q : Request) → Slice (Operand q.width)) (mismatch : E)
    (k : Runtime P E N) (owner : Plan b.val) (cpu : DistributionCpu.Device StandardInput E)
    (host : Nat → Except E Unit) (width : Nat) (translate : E → F) :
    let q := b.val
    let step := fun (u : Request) (x : State u.width) (g : Operand u.width) =>
      outcome (Operand.effect ctx false x g)
    let gs := gates q
    let initial := input (decoded q)
    let actual := Closure.run ctx (storage q.precision) mismatch (banks initial) gs none
    let observed := readBack (n := q.width) actual
    WP.spec (try_gates (Operand.callback ctx) gs initial) (fun raw =>
      Connected host width translate actual (execute (step q) gs.val (decoded q)) raw ∧
      observed.map (Except.map (retained q.precision)) =
        some ((bindOwner (G := Operand) k (fun {u} _ => (gates u).val) step).execute owner) ∧
      observed.map (Except.map grid) =
        some ((terminal (G := Operand) cpu (fun u => (gates u.val).val) (fun u => step u.val)).execute b)) := by
  dsimp only
  rw [precision]
  apply WP.spec_mono (direct ctx mismatch (gates b.val) (decoded b.val) host width translate)
  intro raw h
  have same := h.2.2.1
  exact ⟨same,prepared (G := Operand) b.val k owner (fun {u} _ => (gates u).val)
    (fun _ x g => outcome (Operand.effect ctx false x g)) same,
    measured (G := Operand) b cpu (fun u => (gates u.val).val)
      (fun _ x g => outcome (Operand.effect ctx false x g)) same⟩

-- Every finite decoded field has a common dyadic representation. This is
-- a statement about inputs, not exactness of rounded multiply/add or draws.
set_option exponentiation.threshold 1100 in
theorem finite_grid (p : Precision) (w : Fields) :
    (number p w).den ∣ 2^1074 := by
  have den (m : Nat) : ((m : Rat) / 2^1074).den ∣ 2^1074 := by
    rw [← Nat.cast_ofNat (R := Rat) (n := 2), ← Nat.cast_pow, Rat.natCast_div_eq_divInt]
    exact Int.natCast_dvd_natCast.mp (Rat.den_dvd _ _)
  unfold number
  cases p <;> split_ifs <;> simp only [Rat.den_neg_eq_den] <;> apply den

theorem exact_iff (x : State n) : ExactGrid x ↔ ∀ i, (x i).den ∣ 2^26 := by
  exact ⟨fun h i => (x i).reduced.symm.dvd_of_dvd_mul_left (h i),
    fun h i => dvd_mul_of_dvd_right (h i) _⟩

private theorem square (a : Rat) (exact : a.den ∣ a.num.natAbs * 2^26) :
    (code a : Rat)^2 = a^2 * 2^52 := by
  have mul : (code a : Rat) * a.den = (a.num.natAbs : Rat) * 2^26 := by
    exact_mod_cast (show code a * a.den = a.num.natAbs * 2^26 from Nat.div_mul_cancel exact)
  have absSq : (a.num.natAbs : Rat)^2 = (a.num : Rat)^2 := by
    simpa only [Int.cast_pow,Int.cast_natCast] using
      congrArg (fun z : Int => (z : Rat)) (Int.natAbs_sq a.num)
  have nz : (a.den : Rat) ≠ 0 := by exact_mod_cast a.den_ne_zero
  apply mul_right_cancel₀ (pow_ne_zero 2 nz)
  calc
    _ = ((code a : Rat) * a.den)^2 := (mul_pow _ _ _).symm
    _ = (a.num : Rat)^2 * (2^26)^2 := by rw [mul,mul_pow,absSq]
    _ = _ := by rw [← Rat.den_mul_eq_num a]; ring

-- The factor two is the unit conversion from squared 2^-26 codes to 2^-53.
theorem basis_mass (x : State n) (exact : ExactGrid x) (i : Fin (2^n)) :
    (CpuGrid.squareSum (grid x i false, grid x i true) : Rat) =
      (x (i,false)^2 + x (i,true)^2) * 2^53 := by
  have re := square _ (exact (i,false))
  have im := square _ (exact (i,true))
  simp only [CpuGrid.squareSum,grid,Nat.cast_add,Nat.cast_mul,Nat.cast_ofNat]
  rw [mul_assoc, mul_assoc, ← sq, ← sq, re, im]
  ring

theorem outside_grid (p : Precision) :
    let a := number p ⟨false,0,1⟩
    ¬ a.den ∣ a.num.natAbs * 2^26 := by
  cases p <;> decide +kernel

#print axioms wrong_storage
#print axioms frozen_call
#print axioms direct_users
#print axioms finite_grid
#print axioms exact_iff
#print axioms basis_mass
#print axioms outside_grid
end DistributionImage
