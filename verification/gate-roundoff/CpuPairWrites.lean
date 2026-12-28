import CpuPairSource

namespace CpuWrites
open Aeneas Aeneas.Std QulombPair CpuPairRefinement CpuPlannedOutcome CpuMixedSource
open CpuScalarRoundoff FusionAssembly CpuMixedSchedule NativePlan

-- Match the Rust real lane's two subtractions before normalizing signed terms.
def scalar (r : Rat → Option Rat) (m : Coefficients) (x : Column) (i : Lane) : Option Rat :=
  let k := i.val / 2 * 2
  if i.val % 2 = 0 then do
    let a ← r (m.1 k * x 0)
    let b ← r (m.2 k * x 1)
    let c ← r (a - b)
    let d ← r (m.1 (k+1) * x 2)
    let e ← r (c + d)
    let g ← r (m.2 (k+1) * x 3)
    r (e - g)
  else GateRoundoff.row r (m.1 k) (x 1) (m.2 k) (x 0)
    (m.1 (k+1)) (x 3) (m.2 (k+1)) (x 2)

theorem scalar_order (p : CpuRaw.Precision) (f : GateRoundoff.Format)
    (odd : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (m : Coefficients) (x : Column) (i : Lane) :
    scalar f.round m x (layout p i) = applyPair f.round m.1 m.2 x i := by
  have same : layout p i = i := by cases p <;> fin_cases i <;> rfl
  rw [same]
  by_cases even : i.val % 2 = 0
  · simp [scalar, applyPair, matrix, even, GateRoundoff.row, neg_mul, odd,
      sub_eq_add_neg, Option.bind_map]
  · simp [scalar, applyPair, matrix, even]

-- A failed arithmetic stage is outside the finite domain. The fallback below
-- is unreachable at every visited lane by apply_pair_roundoff in pair_stores.
def transform (p : CpuRaw.Precision) (f : GateRoundoff.Format)
    (m : Coefficients) (a : PairValues Rat) : PairValues Rat :=
  let lane := fun i => (scalar f.round m (pairColumn id a) (layout p i)).getD 0
  Array.make 2#usize [(lane 0,lane 1),(lane 2,lane 3)]

def pairFn (p : CpuRaw.Precision) (f : GateRoundoff.Format) :
    core.ops.function.Fn Coefficients (PairValues Rat) (PairValues Rat) :=
  ⟨⟨⟨fun m a => .ok (transform p f m a)⟩, fun m a => .ok (transform p f m a,m)⟩,
    fun m a => .ok (transform p f m a)⟩

def copyScalar : core.marker.Copy Rat := ⟨⟨.ok,fun _ y => .ok y⟩⟩

abbrev Buff := Slice Rat × Slice Rat
def view {n : Nat} (s : Buff) : State n := decodeState id (s.1.val,s.2.val)

def runPair (p : CpuRaw.Precision) (f : GateRoundoff.Format)
    (m : Coefficients) (stride : Usize) (s : Buff) :=
  simulator.cpu.kernels.pair.apply copyScalar (pairFn p f) s.1 s.2 stride m

theorem actual_pair {n : Nat} (p : CpuRaw.Precision) (f : GateRoundoff.Format)
    (odd : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (t stride : Usize) (valid : t.val < n) (mask : stride.val = 2 ^ t.val)
    (s : Buff) (hr : s.1.val.length = 2^n) (hi : s.2.val.length = 2^n)
    (m : Coefficients) (K : Rat) (fits : 4*K + 6*f.quantum ≤ f.radius)
    (terms : ∀ block off i j, |matrix m.1 m.2 i j *
      view s (readPairCell valid block off j)| ≤ K) :
    runPair p f m stride s ⦃ y => y.1.val.length = 2^n ∧ y.2.val.length = 2^n ∧
      PairStores f t m (view (n := n) s) (view y) (7*f.quantum) ⦄ := by
  apply pair_stores copyScalar (pairFn p f) m (transform p f m) id (fun _ => rfl)
    t stride valid mask s.1 s.2 hr hi f m K _ fits le_rfl terms
  intro block off low high a i y h
  rw [← scalar_order p f odd] at h
  fin_cases i <;> simpa [transform, pairColumn, component, Array.make, h] using
    congrArg (fun z : Option Rat => z.getD 0) h

variable {n : Nat}

def pairOutput (p : CpuRaw.Precision) (f : GateRoundoff.Format)
    (t : Usize) (m : Coefficients) (x : State n) : State n :=
  if h : t.val < n then fun c =>
    let (b,o,i) := pairCoordinates h c
    (scalar f.round m (fun j => x (readPairCell h b o j)) (layout p i)).getD 0
  else x

theorem at_cell (p : CpuRaw.Precision) (f : GateRoundoff.Format)
    (t : Usize) (m : Coefficients) (x : State n) (h : t.val < n) (b o i) :
    pairOutput p f t m x (readPairCell h b o i) =
      (scalar f.round m (fun j => x (readPairCell h b o j)) (layout p i)).getD 0 := by
  have coord : pairCoordinates h (readPairCell h b o i) = (b,o,i) :=
    (pairCoordinates h).apply_symm_apply (b,o,i)
  simp [pairOutput,h,coord]

def PairInput (f : GateRoundoff.Format) (t : Usize) (m : Coefficients)
    (x : State n) (budget : Rat) : Prop :=
  ∃ (h : t.val < n) (K : Rat), 4*K + 6*f.quantum ≤ f.radius ∧ 7*f.quantum ≤ budget ∧
    ∀ b o i j, |matrix m.1 m.2 i j * x (readPairCell h b o j)| ≤ K

-- Sufficient conditions on the represented operands, including a basis
-- input or bounded decoded planes. Shape and publication alone give no bound.
theorem pair_input_of_bounds (f : GateRoundoff.Format) (t : Usize) (m : Coefficients)
    (x : State n) (h : t.val < n) (M X : Rat)
    (coeff : ∀ i j, |matrix m.1 m.2 i j| ≤ M) (state : ∀ c, |x c| ≤ X)
    (fits : 4*(M*X) + 6*f.quantum ≤ f.radius) :
    PairInput f t m x (7*f.quantum) := by
  refine ⟨h,M*X,fits,le_rfl,?_⟩
  intro b o i j
  rw [abs_mul]
  exact mul_le_mul (coeff i j) (state _) (abs_nonneg _) ((abs_nonneg _).trans (coeff i j))

-- Expose the Option *before* getD at each visited lane. A zero stored by
-- the total model outside PairInput cannot serve as this witness.
theorem pair_no_fallback (p : CpuRaw.Precision) (f : GateRoundoff.Format)
    (odd : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (t : Usize) (m : Coefficients) (x : State n) (budget : Rat)
    (ok : PairInput f t m x budget) (h : t.val < n) (b o i) :
    scalar f.round m (fun j => x (readPairCell h b o j)) (layout p i) =
      some (pairOutput p f t m x (readPairCell h b o i)) := by
  obtain ⟨_,K,fits,_,terms⟩ := ok
  obtain ⟨z,hz,_⟩ := apply_pair_roundoff f m.1 m.2 _ i K (terms b o i) fits
  rw [at_cell,scalar_order p f odd,hz]
  rfl

theorem pair_output_stores (p : CpuRaw.Precision) (f : GateRoundoff.Format)
    (odd : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (t : Usize) (m : Coefficients) (x : State n) (budget : Rat)
    (ok : PairInput f t m x budget) :
    PairStores f t m x (pairOutput p f t m x) budget := by
  have total := pair_no_fallback p f odd t m x budget ok
  obtain ⟨h,K,fits,cost,terms⟩ := ok
  refine ⟨h,K,fits,cost,fun b o i => ⟨terms b o i,?_⟩⟩
  rw [← scalar_order p f odd]
  exact total h b o i

-- The value used by the next command is the observation of the generated loop.
theorem returned_pair (p : CpuRaw.Precision) (f : GateRoundoff.Format)
    (odd : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (t stride : Usize) (mask : stride.val = 2 ^ t.val)
    (s : Buff) (hr : s.1.val.length = 2^n) (hi : s.2.val.length = 2^n)
    (m : Coefficients) (budget : Rat) (ok : PairInput f t m (view (n := n) s) budget) :
    runPair p f m stride s ⦃ y => y.1.val.length = 2^n ∧ y.2.val.length = 2^n ∧
      view (n := n) y = pairOutput p f t m (view s) ⦄ := by
  have total := pair_no_fallback p f odd t m (view (n := n) s) budget ok
  obtain ⟨h,K,fits,_,terms⟩ := ok
  apply WP.spec_mono (actual_pair p f odd t stride h mask s hr hi m K fits terms)
  rintro y ⟨r,i,_,_,_,_,w⟩
  refine ⟨r,i,?_⟩
  funext c
  obtain ⟨⟨b,o,j⟩,rfl⟩ := (pairCoordinates h).symm.surjective c
  change view y (readPairCell h b o j) = pairOutput p f t m (view s) (readPairCell h b o j)
  apply Option.some.inj
  rw [← total h b o j,scalar_order p f odd,(w b o j).2]

-- A finite format with a hard cut-off exercises both sides of the
-- precondition. The large first product fails before any cancellation.
private def cut : GateRoundoff.Format where
  round q := if |q| ≤ 4 then some q else none
  radius := 4
  quantum := 0
  error_nonnegative := le_rfl
  round_checked q h := ⟨q, by simp [h],by simp⟩

private def unitReal : Coefficients := (fun _ => 1,fun _ => 0)

example : scalar cut.round unitReal (fun _ => 1) 0 = some 2 ∧
    PairInput cut 0#usize unitReal (n := 1) (fun _ => 1) (7*cut.quantum) := by
  constructor
  · norm_num [scalar,cut,unitReal]
  apply pair_input_of_bounds cut _ _ _ (by decide) 1 1
  · intro i j
    unfold matrix unitReal
    split <;> split <;> norm_num
  · intro c; norm_num
  · norm_num [cut]

example : scalar cut.round unitReal (fun _ => 5) 0 = none ∧
    ¬PairInput cut 0#usize unitReal (n := 1) (fun _ => 5) 0 := by
  constructor
  · norm_num [scalar,cut,unitReal]
  · rintro ⟨h,K,fits,_,terms⟩
    have large := terms ⟨0,by simp⟩ ⟨0,by simp⟩ 0 0
    norm_num [cut,unitReal,matrix] at large fits
    linarith

#print axioms pair_no_fallback
#print axioms pair_input_of_bounds

def DiagonalInput (wide : Bool) (f : GateRoundoff.Format)
    (phase : Basis n → Nat → Phase) (count : Nat) (x : State n) (budget : Rat) : Prop :=
  ∃ (products : Basis n → Nat → Rat) (last magn : Basis n → Rat),
    (∀ i k, k < count → ∀ p, roundedRun wide f.round (phase i) k = some p →
      ∀ a b, |component p a * component (phase i k) b| ≤ products i k) ∧
    (∀ i k, k < count → 2*products i k + 2*f.quantum ≤ f.radius) ∧
    (∀ i p, roundedRun wide f.round (phase i) count = some p →
      ∀ a b, |component p a * component (x (i,false),x (i,true)) b| ≤ last i) ∧
    (∀ i, 2*last i + 2*f.quantum ≤ f.radius) ∧
    (∀ i im, |x (i,im)| ≤ magn i) ∧
    ∀ i, 3*f.quantum + 2*runError f (phase i) count*magn i ≤ budget

theorem diagonal_output (wide : Bool) (f : GateRoundoff.Format)
    (odd : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (phase : Basis n → Nat → Phase) (count : Nat) (x : State n) (budget : Rat)
    (ok : DiagonalInput wide f phase count x budget) :
    DiagonalStores wide f phase count x
      ((diagonalLoop wide f phase count x (List.finRange (2^n))).getD x) budget := by
  obtain ⟨terms,last,magn,hk,hf,hs,hl,hm,cost⟩ := ok
  refine ⟨terms,last,magn,odd,hk,hf,hs,hl,hm,?_,cost⟩
  have total (xs : List (Basis n)) (nd : xs.Nodup) :
      ∃ y, diagonalLoop wide f phase count x xs = some y := by
    induction xs using List.reverseRecOn with
    | nil => exact ⟨x,rfl⟩
    | append_singleton xs i ih =>
      have unique := (List.nodup_append.mp nd).1
      have fresh : i ∉ xs := fun h => (List.nodup_append.mp nd).2.2 i h i (by simp) rfl
      obtain ⟨y,hy⟩ := ih unique
      have old := diagonal_lanes wide f phase count x y xs unique hy i
      rw [ite_eq_right fresh] at old
      obtain ⟨z,hz,_⟩ := diagonal_run_budget wide f (phase i) count (x (i,false),x (i,true))
        (terms i) (last i) (magn i) odd (hk i) (hf i) (hs i) (hl i) (by
          intro b; cases b <;> exact hm i _)
      have steps := diagonal_steps wide f phase i
      rw [Option.some.inj old] at hz
      cases hp : roundedRun wide f.round (phase i) count with
      | none => simp [hp] at hz
      | some p =>
        simp [hp] at hz
        unfold diagonalLoop at hy ⊢
        rw [List.foldlM_append,hy]
        simp [List.foldlM_cons,steps,hp,hz,Bind.bind,Option.bind]
  obtain ⟨y,hy⟩ := total _ (List.nodup_finRange _)
  rw [hy]; rfl

def wide : CpuRaw.Precision → Bool | .f32 => false | .f64 => true

#print axioms returned_pair
#print axioms diagonal_output
end CpuWrites
