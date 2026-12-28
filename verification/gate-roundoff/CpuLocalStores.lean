import CpuRotationWalk
import CpuLoweringExecution

namespace CpuPlannedOutcome
open Aeneas.Std NativePlan CpuMixedSchedule

abbrev Coefficients := FusionAssembly.Plane × FusionAssembly.Plane

-- The packed command owns its rounded coefficients. A diagonal run
-- consumes each factor at the same basis, in the order of its payload.
noncomputable def storedCommand {n : Nat}
    (source : G → Cell n → Cell n → Rat) (target : G → Usize) (get : G → Coefficients)
    (factor : G → Basis n → Rat × Rat) :
    CpuCommand G Usize Coefficients → Cell n → Cell n → Rat
  | .packed t m => CpuMixedSource.exactPairMatrix t (CpuMixedSource.storedMatrix m.1 m.2)
  | .original g => CpuMixedSource.exactPairMatrix (target g)
      (CpuMixedSource.storedMatrix (get g).1 (get g).2)
  | .barrier b => CpuLoweringExecution.sequenceRows source b.payload
  | .diagonal gs => diagonalRows fun i =>
      CpuScalarRoundoff.exactRun (fun k => (gs[k]?.map fun g => factor g i).getD (1,0)) gs.length

-- For any mixture of eligible diagonal families, reading the projected
-- factors in payload order is equivalent to the original serial action.
theorem diagonal_action {n : Nat} (source : G → Cell n → Cell n → Rat)
    (target : G → Usize) (get : G → Coefficients) (factor : G → Basis n → Rat × Rat)
    (gs : List G) (x : State n) :
    GateRoundoff.act (storedCommand source target get factor (.diagonal gs)) x =
      gs.foldl (fun v g => GateRoundoff.act (diagonalRows (factor g)) v) x := by
  funext out
  obtain ⟨i, im⟩ := out
  let phase := fun k : Nat => (gs[k]?.map fun g => factor g i).getD (1,0)
  let run := fun k => (gs.take k).foldl (fun v g => GateRoundoff.act (diagonalRows (factor g)) v) x
  have serial (k : Nat) (hk : k ≤ gs.length) :
      CpuScalarRoundoff.exactSerial phase (x (i,false), x (i,true)) k =
        (run k (i,false), run k (i,true)) := by
    induction k with
    | zero => simp [CpuScalarRoundoff.exactSerial, run]
    | succ k ih =>
      have inside : k < gs.length := hk
      rw [CpuScalarRoundoff.exactSerial, ih (by omega)]
      have next : run (k+1) = GateRoundoff.act (diagonalRows (factor gs[k])) (run k) := by
        unfold run
        rw [List.take_succ_eq_append_getElem inside, List.foldl_append, List.foldl_cons, List.foldl_nil]
      rw [next, diagonal_row_action, diagonal_row_action]
      simp [phase, inside, ScalarAngle.phaseMul]
  have eq := (CpuScalarRoundoff.exact_diagonal_matches_serial phase
    (x (i,false), x (i,true)) gs.length).trans (serial gs.length le_rfl)
  simp only [run, List.take_length, ScalarAngle.phaseMul, Prod.mk.injEq] at eq
  rw [storedCommand, diagonal_row_action]
  cases im
  · exact eq.1
  · exact eq.2

open CpuMixedSource CpuScalarRoundoff FusionAssembly

-- Only primitive products and the actual rounded lane stores are supplied.
def PairStores {n : Nat} (f : GateRoundoff.Format) (t : Usize) (m : Coefficients)
    (x y : State n) (budget : Rat) : Prop :=
  ∃ (valid : t.val < n) (K : Rat), 4*K + 6*f.quantum ≤ f.radius ∧ 7*f.quantum ≤ budget ∧
    ∀ block off i,
      let read := fun j => x (readPairCell valid block off j)
      (∀ j, |matrix m.1 m.2 i j * read j| ≤ K) ∧
      applyPair f.round m.1 m.2 read i = some (y (readPairCell valid block off i))

-- The callback supplies only the rounded arithmetic on a two-element
-- argument. The generated loop establishes the addresses, writes and shape.
open Aeneas QulombPair CpuPairRefinement in
theorem pair_stores {T F : Type} [Inhabited T]
    (copy : core.marker.Copy T) (inst : core.ops.function.Fn F (PairValues T) (PairValues T))
    (transform : F) (model : PairValues T → PairValues T) (decode : T → Rat)
    (hfun : ∀ a, inst.call transform a = .ok (model a))
    {n : Nat} (t stride : Usize) (valid : t.val < n) (hstride : stride.val = 2 ^ t.val)
    (re im : Slice T) (hre : re.val.length = 2 ^ n) (him : im.val.length = 2 ^ n)
    (f : GateRoundoff.Format) (m : Coefficients) (K budget : Rat)
    (fits : 4*K + 6*f.quantum ≤ f.radius) (enough : 7*f.quantum ≤ budget)
    (products : ∀ block off i j, |matrix m.1 m.2 i j *
      decodeState decode (re.val, im.val) (readPairCell valid block off j)| ≤ K)
    (decoded : ∀ (block : Fin (2^(n-(t.val+1)))) (off : Fin (2^t.val)),
      let low := PairIndex.encode (block.val, 0, off)
      let high := PairIndex.encode (block.val, 1, off)
      let a := Array.make 2#usize [amplitude (re.val, im.val) low, amplitude (re.val, im.val) high]
      ∀ i y, applyPair f.round m.1 m.2 (pairColumn decode a) i = some y →
        pairColumn decode (model a) i = y) :
    simulator.cpu.kernels.pair.apply copy inst re im stride transform ⦃ final =>
      final.1.val.length = 2^n ∧ final.2.val.length = 2^n ∧ PairStores f t m
        (decodeState (n := n) decode (re.val, im.val))
        (decodeState decode (final.1.val, final.2.val)) budget ⦄ := by
  apply WP.spec_mono (actual_pair_loop_applies_to_every_original_pair
    copy inst transform model hfun valid stride hstride re im hre him)
  rintro final ⟨hr, hi, coverage⟩
  refine ⟨hr.trans hre, hi.trans him, valid, K, fits, enough, ?_⟩
  intro block off i
  refine ⟨products block off i, ?_⟩
  let low := PairIndex.encode (block.val, 0, off)
  let high := PairIndex.encode (block.val, 1, off)
  let values := Array.make 2#usize [amplitude (re.val, im.val) low, amplitude (re.val, im.val) high]
  have initial : (fun j => decodeState decode (re.val, im.val) (readPairCell valid block off j)) =
      pairColumn decode values := funext (decode_pair_cell valid decode _ block off)
  obtain ⟨y, rounded, _⟩ := apply_pair_roundoff f m.1 m.2 _ i K (products block off i) fits
  rw [initial] at rounded
  have stored : pairColumn decode (model values) i = y := decoded block off i y rounded
  rw [initial, rounded, ← stored, decode_pair_cell]
  rcases coverage block.val off block.isLt with ⟨a,b⟩
  change amplitude (final.1.val, final.2.val) low = (model values).val[0]! at a
  change amplitude (final.1.val, final.2.val) high = (model values).val[1]! at b
  have pick : i.val / 2 = 0 ∨ i.val / 2 = 1 := by have := i.isLt; omega
  rcases pick with h | h <;> simp [pairColumnAt, pairColumn, Array.make, h, low, high, a, b]

private theorem pair_error {n : Nat} (f : GateRoundoff.Format) (t : Usize)
    (m : Coefficients) (x y : State n) (budget : Rat) (stores : PairStores f t m x y budget) :
    ∀ i, |y i - GateRoundoff.act (exactPairMatrix t (storedMatrix m.1 m.2)) x i| ≤ budget := by
  obtain ⟨valid, K, fits, enough, lanes⟩ := stores
  rw [active_stored_reference t valid]
  apply pair_bound_on_state valid
  intro block off i
  obtain ⟨each, wrote⟩ := lanes block off i
  obtain ⟨v, read, bound⟩ := apply_pair_roundoff f m.1 m.2 _ i K each fits
  rw [wrote] at read
  exact (Option.some.inj read) ▸ bound.trans enough

-- The checked Rust loop snapshots both lanes before updating either one.
-- The gate fold is restarted for each basis index.
def diagonalLoop {n : Nat} (wide : Bool) (f : GateRoundoff.Format)
    (phase : Basis n → Nat → Phase) (count : Nat) (x : State n)
    (indices : List (Basis n)) : Option (State n) :=
  indices.foldlM (fun v i => do
    let p ← (List.range count).foldlM
      (fun p k => runStep wide f.round p (phase i k)) (1,0)
    let z ← runStore wide f.round p (v (i,false), v (i,true))
    return fun j => if j.1 = i then component z j.2 else v j) x

theorem diagonal_steps {n : Nat} (wide : Bool) (f : GateRoundoff.Format)
    (phase : Basis n → Nat → Phase) (a : Basis n) (k : Nat) :
      (List.range k).foldlM (fun p j => runStep wide f.round p (phase a j)) (1,0) =
        roundedRun wide f.round (phase a) k := by
    induction k with
    | zero => rfl
    | succ k ih =>
      rw [List.range_succ, List.foldlM_append, ih, roundedRun]
      cases roundedRun wide f.round (phase a) k with
      | none => rfl
      | some p =>
        simp [List.foldlM_cons, Bind.bind, Option.bind]
        cases runStep wide f.round p (phase a k) <;> rfl

theorem diagonal_lanes {n : Nat} (wide : Bool) (f : GateRoundoff.Format)
    (phase : Basis n → Nat → Phase) (count : Nat) (x y : State n)
    (indices : List (Basis n)) (unique : indices.Nodup)
    (ran : diagonalLoop wide f phase count x indices = some y) (i : Basis n) :
    (if i ∈ indices then (roundedRun wide f.round (phase i) count).bind
      (fun p => runStore wide f.round p (x (i,false), x (i,true)))
     else some (x (i,false), x (i,true))) = some (y (i,false), y (i,true)) := by
  have steps := diagonal_steps wide f phase
  induction indices generalizing x with
  | nil =>
    change some x = some y at ran
    simp [Option.some.inj ran]
  | cons a rest ih =>
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp unique
    unfold diagonalLoop at ran
    rw [List.foldlM_cons] at ran
    simp only [steps, Bind.bind, Option.bind] at ran
    cases hp : roundedRun wide f.round (phase a) count with
    | none => simp [hp] at ran
    | some p =>
      cases hz : runStore wide f.round p (x (a,false), x (a,true)) with
      | none => simp [hp, hz] at ran
      | some z =>
        have next := ih (fun j => if j.1 = a then component z j.2 else x j) tail
          (by simpa [diagonalLoop, steps, hp, hz, Bind.bind, Option.bind] using ran)
        by_cases same : i = a
        · subst i
          simpa [fresh, hp, hz, component] using next
        · simpa [same] using next

def DiagonalStores {n : Nat} (wide : Bool) (f : GateRoundoff.Format)
    (phase : Basis n → Nat → Phase) (count : Nat) (x y : State n) (budget : Rat) : Prop :=
  ∃ (products : Basis n → Nat → Rat) (last magn : Basis n → Rat),
    (∀ q, f.round (-q) = (f.round q).map Neg.neg) ∧
    (∀ i k, k < count → ∀ p, roundedRun wide f.round (phase i) k = some p →
      ∀ a b, |component p a * component (phase i k) b| ≤ products i k) ∧
    (∀ i k, k < count → 2*products i k + 2*f.quantum ≤ f.radius) ∧
    (∀ i p, roundedRun wide f.round (phase i) count = some p →
      ∀ a b, |component p a * component (x (i,false),x (i,true)) b| ≤ last i) ∧
    (∀ i, 2*last i + 2*f.quantum ≤ f.radius) ∧
    (∀ i im, |x (i,im)| ≤ magn i) ∧
    diagonalLoop wide f phase count x (List.finRange (2^n)) = some y ∧
    ∀ i, 3*f.quantum + 2*runError f (phase i) count*magn i ≤ budget

def controlledRead {n : Nat} (t : Fin n) (i : Basis n) (j : Lane) : Cell n :=
  let peer : Basis n := ⟨i.val ^^^ 2^t.val,
    Nat.xor_lt_two_pow i.isLt (Nat.pow_lt_pow_right (by decide) t.isLt)⟩
  (if (j.val / 2 != 0) = i.val.testBit t.val then i else peer, j.val % 2 != 0)

def controlledLane {n : Nat} (t : Fin n) (i : Basis n) (im : Bool) : Lane :=
  if i.val.testBit t.val then (if im then 3 else 2) else (if im then 1 else 0)

theorem controlled_coordinates {n : Nat} (t : Fin n) (i : Basis n) (im : Bool)
    (j : Lane) (q : Nat) :
    (controlledRead t i j).1.val.testBit q =
      (if q = t.val then j.val / 2 != 0 else i.val.testBit q) ∧
    (controlledRead t i j).2 = (j.val % 2 != 0) ∧
    controlledRead t i (controlledLane t i im) = (i,im) := by
  constructor
  · by_cases target : q = t.val
    · subst q
      cases h : i.val.testBit t.val <;> cases k : (j.val / 2 != 0) <;>
        simp [controlledRead, h, k, Nat.testBit_xor]
    · simp only [controlledRead, target, ↓reduceIte]
      split <;> simp [Nat.testBit_xor, Ne.symm target]
  · refine ⟨rfl, ?_⟩
    cases h : i.val.testBit t.val <;> cases im <;>
      simp [controlledRead, controlledLane, h]

-- A barrier can be a signed copy, a controlled pair, a Pauli rotation
-- or a dense row. Index the scalar writes by their action on *any* input.
-- There is no constructor for an arbitrary final value or error estimate.
inductive RowStore {n : Nat} (f : GateRoundoff.Format) (x : State n) :
    (State n → Rat) → Rat → Rat → Prop
  | pair (t : Usize) (m : Coefficients) (y : State n) (i : Cell n) (budget : Rat) :
      PairStores f t m x y budget →
      RowStore f x (fun v => GateRoundoff.act (exactPairMatrix t (storedMatrix m.1 m.2)) v i)
        (y i) budget
  | controlled {z} (t : Fin n) (i : Basis n) (im : Bool) (cs : List Nat)
      (ideal actual : Coefficients) (E M K : Rat) :
      (BasisPermutation.enabled cs i.val = false → z = x (i,im)) →
      (BasisPermutation.enabled cs i.val = true → 0 ≤ M ∧
        (∀ k < 4, |actual.1 k - ideal.1 k| ≤ E ∧ |actual.2 k - ideal.2 k| ≤ E) ∧
        (∀ j, |x (controlledRead t i j)| ≤ M) ∧
        (∀ j, |matrix actual.1 actual.2 (controlledLane t i im) j * x (controlledRead t i j)| ≤ K) ∧
        4*K + 6*f.quantum ≤ f.radius ∧
        applyPair f.round actual.1 actual.2 (x ∘ controlledRead t i) (controlledLane t i im) = some z) →
      RowStore f x (fun v => if BasisPermutation.enabled cs i.val then GateRoundoff.act (matrix ideal.1 ideal.2)
        (v ∘ controlledRead t i) (controlledLane t i im) else v (i,im)) z
        (if BasisPermutation.enabled cs i.val then 7*f.quantum + 4*E*M else 0)
  | zero : RowStore f x (fun _ => 0) 0 0
  | read (j : Cell n) : RowStore f x (fun v => v j) (x j) 0
  | neg {a u e} : RowStore f x a u e → RowStore f x (fun v => -a v) (-u) e
  | scale {a u e z} (c d : Rat) : RowStore f x a u e →
      |d*u| ≤ f.radius → f.round (d*u) = some z →
      RowStore f x (fun v => c*a v) z (f.quantum + |d-c| * |u| + |c| * e)
  | add {a b u v e h z} : RowStore f x a u e → RowStore f x b v h →
      |u+v| ≤ f.radius → f.round (u+v) = some z →
      RowStore f x (fun w => a w + b w) z (f.quantum + (e+h))

theorem RowStore.error {n : Nat} {f : GateRoundoff.Format} {x : State n}
    {a : State n → Rat} {u e : Rat} (writes : RowStore f x a u e) : |u - a x| ≤ e := by
  have primitive {t z : Rat} (fits : |t| ≤ f.radius) (got : f.round t = some z) :
      |z - t| ≤ f.quantum := by
    obtain ⟨v, eq, bound⟩ := f.round_checked t fits
    rw [got] at eq
    exact Option.some.inj eq ▸ bound
  induction writes with
  | pair t m y i budget stores => exact pair_error f t m x y budget stores i
  | controlled t i im cs ideal actual E M K keep active =>
    cases on : BasisPermutation.enabled cs i.val with
    | false => simp [keep on]
    | true =>
      obtain ⟨positive, coeffs, bounded, products, fits, store⟩ := active on
      obtain ⟨v, got, err⟩ := apply_pair_roundoff f actual.1 actual.2
        (x ∘ controlledRead t i) (controlledLane t i im) K products fits
      rw [store] at got
      exact Option.some.inj got ▸ pair_budget actual.1 actual.2 ideal.1 ideal.2
        (x ∘ controlledRead t i) v _ E M _ positive coeffs bounded err
  | zero | read => simp
  | neg _ ih => simpa only [neg_sub_neg, abs_sub_comm] using ih
  | @scale a u e z c d _ fits got ih =>
    rw [add_assoc]
    apply le_trans (abs_sub_le z (d*u) _)
    apply add_le_add (primitive fits got)
    rw [show d*u - c*a x = (d-c)*u + c*(u-a x) by ring]
    apply le_trans (abs_add_le _ _)
    rw [abs_mul, abs_mul]
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_left ih (abs_nonneg _))
  | @add a b u v e h z _ _ fits got left right =>
    apply le_trans (abs_sub_le z (u+v) _)
    apply add_le_add (primitive fits got)
    rw [show u+v - (a x+b x) = (u-a x)+(v-b x) by ring]
    exact (abs_add_le _ _).trans (add_le_add left right)

-- Each complex product (or rotation component) is a pair of rounded
-- products followed by one rounded addition or subtraction.
def twoProducts (r : Rat → Option Rat) (sub : Bool) (a b u v : Rat) : Option Rat := do
  let p ← r (a*u)
  let q ← r (b*v)
  r (if sub then p-q else p+q)

theorem two_product_store {n : Nat} {f : GateRoundoff.Format} {x : State n}
    {a b : State n → Rat} {u v e h z : Rat}
    (left : RowStore f x a u e) (right : RowStore f x b v h)
    (sub : Bool) (c d c' d' : Rat)
    (pFits : |c'*u| ≤ f.radius) (qFits : |d'*v| ≤ f.radius)
    (fits : ∀ p q, f.round (c'*u) = some p → f.round (d'*v) = some q →
      |if sub then p-q else p+q| ≤ f.radius)
    (got : twoProducts f.round sub c' d' u v = some z) :
    RowStore f x (fun w => if sub then c*a w - d*b w else c*a w + d*b w) z
      (f.quantum + ((f.quantum + |c'-c| * |u| + |c| * e) +
        (f.quantum + |d'-d| * |v| + |d| * h))) := by
  obtain ⟨p, hp, _⟩ := f.round_checked _ pFits
  obtain ⟨q, hq, _⟩ := f.round_checked _ qFits
  have last := fits p q hp hq
  have l := RowStore.scale c c' left pFits hp
  have r := RowStore.scale d d' right qFits hq
  cases sub <;> simp only [twoProducts, hp, hq, Bool.false_eq_true,
    ↓reduceIte, sub_eq_add_neg] at got last l r ⊢
  · exact .add l r last got
  · exact .add l (.neg r) last got

-- The generic and four-column kernels accumulate in column order from zero.
theorem dense_store {n : Nat} {f : GateRoundoff.Format} {x : State n}
    (columns : List C) (term : C → State n → Rat) (value cost : C → Rat)
    (products : ∀ c ∈ columns, RowStore f x (term c) (value c) (cost c))
    (fits : ∀ (pre : List C) c tail, columns = pre ++ c :: tail →
      ∀ acc, pre.foldlM (fun s j => f.round (s + value j)) 0 = some acc →
        |acc + value c| ≤ f.radius)
    (z : Rat) (got : columns.foldlM (fun s c => f.round (s + value c)) 0 = some z) :
    RowStore f x (fun w => (columns.map fun c => term c w).sum) z
      (columns.foldl (fun e c => f.quantum + (e + cost c)) 0) := by
  induction columns using List.reverseRecOn generalizing z with
  | nil =>
    have hz : (0 : Rat) = z := Option.some.inj got
    subst z
    exact .zero
  | append_singleton cs c ih =>
    rw [List.foldlM_append] at got
    cases first : cs.foldlM (fun s j => f.round (s + value j)) 0 with
    | none => simp [first] at got
    | some acc =>
      have step : f.round (acc + value c) = some z := by simpa [first] using got
      have prev := ih (fun j hj => products j (List.mem_append_left _ hj))
        (fun pre j tail eq => fits pre j (tail ++ [c]) (by simp [eq])) acc first
      have last := products c (by simp)
      simp only [List.map_append, List.map_singleton, List.sum_append, List.sum_singleton,
        List.foldl_append, List.foldl_cons, List.foldl_nil]
      exact .add prev last (fits cs c [] rfl acc first) step

theorem permutation_store {n : Nat} (f : GateRoundoff.Format) (x : State n)
    (perm : Basis n ≃ Basis n) (i : Cell n) :
    RowStore f x (fun v => GateRoundoff.act (barrier perm) v i)
      (x (perm.symm i.1,i.2)) 0 := by
  simp only [barrier_reads_same_plane]
  exact .read _

theorem cz_store {n : Nat} (f : GateRoundoff.Format) (x : State n) (c t : Fin n)
    (i : Basis n) (im : Bool) :
    RowStore f x (fun v => GateRoundoff.act (diagonalRows (fun j : Basis n =>
      (if j.val.testBit c.val && j.val.testBit t.val then -1 else 1, 0))) v (i, im))
      (x (i,im) * NativeScalarCpu.czSign c.val t.val i.val) 0 := by
  have bit (q : Nat) : ((i.val >>> q) &&& 1) = 1 ↔ i.val.testBit q = true := by
    simp [Nat.testBit_eq_decide_div_mod_eq, Nat.shiftRight_eq_div_pow]
  simp only [diagonal_row_action, NativeScalarCpu.czSign, bit, Bool.and_eq_true]
  by_cases both : i.val.testBit c.val = true ∧ i.val.testBit t.val = true
  · cases im <;> simp [both] <;> exact .neg (.read _)
  · cases im <;> simp [both] <;> exact .read _

-- X/Y/Z products, including the partner phase before a rotation, just
-- select one signed component. No assumption about a trigonometric identity.
theorem pauli_store {n : Nat} (f : GateRoundoff.Format) (x : State n)
    (p : BitVec 2) (j : Basis n) (im : Bool) :
    let row := fun v : State n => component
      (ScalarAngle.phaseMul (CpuRotationWalk.unitPhase p) (v (j,false),v (j,true))) im
    RowStore f x row (row x) 0 := by
  have cases4 : p = 0 ∨ p = 1 ∨ p = 2 ∨ p = 3 := by decide +revert
  rcases cases4 with rfl | rfl | rfl | rfl <;> cases im <;>
    simp [component, ScalarAngle.phaseMul, CpuRotationWalk.unitPhase] <;>
    first | exact .read _ | exact .neg (.read _)

theorem rotation_store {n : Nat} (f : GateRoundoff.Format) (x : State n)
    (wide : Bool) (sites : List CpuRotationWalk.Site) (i j : Basis n) (im : Bool)
    (c s c' s' z : Rat) :
    let phase := CpuRotationWalk.sourcePhase wide sites j.val
    let other := fun v : State n => component
      (ScalarAngle.phaseMul phase (v (j,false),v (j,true))) (!im)
    |c'*x (i,im)| ≤ f.radius → |s'*other x| ≤ f.radius →
    (∀ p q, f.round (c'*x (i,im)) = some p → f.round (s'*other x) = some q →
      |if im then p-q else p+q| ≤ f.radius) →
    twoProducts f.round im c' s' (x (i,im)) (other x) = some z →
    RowStore f x (fun v => component (PauliAngle.mix c s (v (i,false),v (i,true))
      (v (j,false),v (j,true)) phase) im) z
      (f.quantum + ((f.quantum + |c'-c| * |x (i,im)|) +
        (f.quantum + |s'-s| * |other x|))) := by
  intro phase other hp hq fits got
  have peer : RowStore f x other (other x) 0 := by
    unfold other phase
    rw [CpuRotationWalk.phase_at]
    exact pauli_store f x _ j (!im)
  have actual := two_product_store (.read (i,im)) peer im c s c' s' hp hq fits got
  have eq : (fun v : State n => component (PauliAngle.mix c s (v (i,false),v (i,true))
      (v (j,false),v (j,true)) phase) im) =
      fun v => if im then c*v (i,im) - s*other v else c*v (i,im) + s*other v := by
    funext v
    cases im <;> simp [component, PauliAngle.mix, PauliAngle.add, ScalarAngle.scale,
      ScalarAngle.phaseMul, PauliAngle.minusI, other, sub_eq_add_neg]
    ring
  rw [eq]
  simpa only [mul_zero, add_zero] using actual

def Writes {n : Nat} (wide : Bool) (f : GateRoundoff.Format)
    (source : G → Cell n → Cell n → Rat) (target : G → Usize) (get : G → Coefficients)
    (factor : G → Basis n → Phase) (x y : State n) (budget : Rat) :
    CpuCommand G Usize Coefficients → Prop
  | .packed t m => PairStores f t m x y budget
  | .original g => PairStores f (target g) (get g) x y budget
  | .diagonal gs => DiagonalStores wide f
      (fun i k => (gs[k]?.map fun g => factor g i).getD (1,0)) gs.length x y budget
  | .barrier b => ∀ i, ∃ e ≤ budget, RowStore f x
      (fun v => GateRoundoff.act (CpuLoweringExecution.sequenceRows source b.payload) v i) (y i) e

theorem writes_error {n : Nat} (wide : Bool) (f : GateRoundoff.Format)
    (source : G → Cell n → Cell n → Rat) (target : G → Usize) (get : G → Coefficients)
    (factor : G → Basis n → Phase) (x y : State n) (budget : Rat)
    (op : CpuCommand G Usize Coefficients)
    (wrote : Writes wide f source target get factor x y budget op) :
    ∀ i, |y i - GateRoundoff.act (storedCommand source target get factor op) x i| ≤ budget := by
  cases op with
  | packed t m => exact pair_error f t m x y budget wrote
  | original g => exact pair_error f (target g) (get g) x y budget wrote
  | barrier b =>
    intro i
    obtain ⟨_, enough, row⟩ := wrote i
    exact row.error.trans enough
  | diagonal gs =>
    obtain ⟨products, last, magn, sign, each, fits, store, finalFits, input, rows, enough⟩ := wrote
    intro i
    exact (diagonal_source_local wide f _ gs.length x y products last magn sign each fits store
      finalFits input (fun j => by
        simpa using diagonal_lanes wide f _ gs.length x y (List.finRange (2^n))
          (List.nodup_finRange _) rows j) i).trans (enough i.1)

end CpuPlannedOutcome
