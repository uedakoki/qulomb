import CapturedDensity
import GpuDensityExact
import GpuDensityWidth

/- These are arithmetic slices, not an operational semantics for either driver.
   Use an exact interpretation for comparison with the actual CubeCL source.
   In particular, fused and non-fused operations are NOT interchangeable in f32. -/
namespace DensityCapture
open CapturedDensity NativeDensityCell

inductive Backend where | metal | cuda

def exactOps : Arithmetic ℚ :=
  ⟨Neg.neg, (·*·), (·*·), fun a b c => a*b+c, (·+·)⟩

def step (backend : Backend) :=
  match backend with
  | .metal => mslStep exactOps
  | .cuda => ptxStep exactOps

theorem update_match (backend : Backend) (a l s r : ℚ × ℚ) :
    step backend a l s r = update (·+·) (·-·) (·*·) a l s r := by
  cases backend <;> simp only [step, mslStep, ptxStep, exactOps, update] <;> congr 1 <;> ring

-- The incoming loop values denote the corresponding source pack and
-- replacement results. The unrolled PTX control is not proved by this mapping.
def loaded (backend : Backend) (len dim index op i j : Nat) (targets : List Nat) :=
  let offsets := match backend with | .metal => mslOffsets | .cuda => ptxOffsets
  offsets len dim op (extractBits (index/len) targets) (extractBits (index%len) targets)
    i j (replaceBits (index/len) i targets) (replaceBits (index%len) j targets)

theorem loads_match (backend : Backend) (len dim index op i j : Nat) (targets : List Nat)
    (fits : let (a,b,c) := addresses len dim index op i j targets
            a < 2^32 ∧ b < 2^32 ∧ c < 2^32) :
    loaded backend len dim index op i j targets = addresses len dim index op i j targets := by
  simp only [addresses] at fits
  obtain ⟨l,s,r⟩ := fits
  cases backend <;> simp only [loaded, mslOffsets, ptxOffsets, addresses, word,
    Nat.mod_add_mod, Nat.add_mod_mod, Nat.mul_mod_mod, Nat.mod_mul_mod,
    Nat.mul_comm (dim*dim) op, Nat.add_comm (replaceBits (index%len) j targets)
      (replaceBits (index/len) i targets * len),
    Nat.mod_eq_of_lt l, Nat.mod_eq_of_lt s, Nat.mod_eq_of_lt r]

theorem diagonal_match (backend : Backend) (len i : Nat) (active : i < len)
    (fits : len*len < 2^32) :
    (match backend with | .metal => mslDiag | .cuda => ptxDiag) len i = i*len+i := by
  have bound := Nat.lt_trans
    (GpuDensityLayout.source_diagonal_observable len i active id).1 fits
  cases backend <;> simp only [mslDiag, ptxDiag, word, Nat.mod_add_mod, Nat.mod_eq_of_lt bound]

private theorem fold_match {A B : Type} (xs : List A) (f g : B → A → B) (b : B)
    (same : ∀ x ∈ xs, ∀ acc, f acc x = g acc x) : xs.foldl f b = xs.foldl g b := by
  induction xs generalizing b with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldl_cons, List.foldl_cons, same x (by simp)]
    exact ih _ (fun y hy => same y (by simp [hy]))

-- The branch/row/column walk, guard and final writes come from the source
-- control model. Only load indices and arithmetic come from the captures.
def capturedEffects (backend : Backend) (len dim ops index : Nat) (targets : List Nat)
    (rho payload : Nat → ℚ × ℚ) :=
  if index < word (len*len) then
    some (index,(walk dim ops).foldl (fun a (op,i,j) =>
      let (l,s,r) := loaded backend len dim index op i j targets
      step backend a (payload l) (rho s) (payload r)) (0,0))
  else none

theorem captured_as_source (backend : Backend) (n index ops : Nat) (targets metadata : List Nat)
    (valid : ∀ q ∈ targets, q < n)
    (chosen : NativeDensityHost.addressWidth ((2^n)*(2^n))
      (ops*((2^targets.length)*(2^targets.length))) metadata = 32)
    (rho payload : Nat → ℚ × ℚ) :
    capturedEffects backend (2^n) (2^targets.length) ops index targets rho payload =
      effects (2^n) (2^targets.length) ops index targets 0 (·+·) (·-·) (·*·) rho payload := by
  obtain ⟨state, table, _⟩ := (GpuDensityWidth.u32_iff _ _ _).mp chosen
  simp only [capturedEffects, effects, word, Nat.mod_eq_of_lt state]
  split
  · rename_i active
    apply congrArg some
    apply congrArg (Prod.mk index)
    apply fold_match
    rintro ⟨op,i,j⟩ member acc
    simp only [walk, List.mem_flatMap, List.mem_map, List.mem_range, Prod.mk.injEq] at member
    rcases member with ⟨o,ho,r,hr,c,hc,rfl,rfl,rfl⟩
    have bounds := GpuDensityLayout.source_width_covers_addresses 32 n index ops o r c
      targets valid active ho hr hc (Nat.max_lt.mpr ⟨state,table⟩)
    simp only [loads_match backend _ _ _ _ _ _ _ bounds.2, update_match]
  · rfl


-- Compose the exact one-channel value with the separate diagonal launch.
-- The host/writer premise states only where that cell is handed off; the
-- value of the written cell and the address read are both conclusions.
open Lean.Grind in
theorem diagonal_channel {R : Type} [Lean.Grind.CommSemiring R] (star : R → R)
    (re im : R → ℚ) (zeroRe : re 0 = 0) (zeroIm : im 0 = 0)
    (addRe : ∀ a b, re (a+b) = re a + re b) (addIm : ∀ a b, im (a+b) = im a + im b)
    (mulRe : ∀ a b, re (a*b) = re a * re b - im a * im b)
    (mulIm : ∀ a b, im (a*b) = re a * im b + im a * re b)
    (starRe : ∀ a, re (star a) = re a) (starIm : ∀ a, im (star a) = -im a)
    (backend : Backend) (n basis ops : Nat) (targets metadata : List Nat)
    (valid : ∀ q ∈ targets, q < n) (active : basis < 2^n)
    (chosen : NativeDensityHost.addressWidth ((2^n)*(2^n))
      (ops*((2^targets.length)*(2^targets.length))) metadata = 32)
    (state payload : Nat → R) (freshReal : Nat → ℚ)
    (handoff : ∀ a b, capturedEffects backend (2^n) (2^targets.length) ops
      (basis*2^n+basis) targets (fun s => (re (state s),im (state s)))
        (fun k => (re (payload k),im (payload k))) = some (basis*2^n+basis,(a,b)) →
        freshReal (basis*2^n+basis) = a) :
    let dim := 2^targets.length
    let matrix := fun op row col => payload (op*(dim*dim)+row*dim+col)
    let localRho := fun i j => state (replaceBits basis i targets * 2^n + replaceBits basis j targets)
    let coord := extractBits basis targets
    freshReal ((match backend with | .metal => mslDiag | .cuda => ptxDiag) (2^n) basis) =
      re (Kraus.channel (List.range dim) star ((List.range ops).map matrix) localRho coord coord) := by
  obtain ⟨cell, row, col, _⟩ := GpuDensityLayout.source_diagonal_observable (2^n) basis active id
  have eq := GpuDensityExact.source_exact_cell star re im zeroRe zeroIm addRe addIm mulRe mulIm
    starRe starIm n _ ops targets state payload cell
  dsimp only at eq ⊢
  rw [← captured_as_source backend n _ ops targets metadata valid chosen] at eq
  simp only [row, col] at eq
  rw [diagonal_match backend _ _ active ((GpuDensityWidth.u32_iff _ _ _).mp chosen).1]
  exact handoff _ _ eq

#print axioms diagonal_channel
#print axioms captured_as_source
#print axioms diagonal_match
end DensityCapture
