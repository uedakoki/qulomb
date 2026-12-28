import CpuJointMeasurement
import CpuRemeasure
import CpuMixedPermutation

namespace CpuJointMass
open CpuShotTrace CpuJointMeasurement CpuMeasurementCallback
open CpuMixedSchedule (Basis cnot swap pairStore)
open JointMeasurement (Amplitude project scale normOn joint)
open Lean.Grind

/-- This is the exact-copy sublanguage, not any CPU gate which happens
    to keep the same register size. Its gates need not commute. -/
inductive PermutationGate (n : Nat) where
  | cnot (control target : Fin n) (valid : target.val ≠ control.val)
  | swap (left right : Fin n) (valid : left.val ≠ right.val)

def perm : PermutationGate n → (Basis n → Basis n)
  | .cnot c t different => cnot c t different
  | .swap a b different => swap a b different

def ownedStores (g : PermutationGate n) (mem : Basis n → V) : Basis n → V :=
  match g with
  | .cnot c t _ => (List.finRange (2^n)).foldl
    (pairStore (CpuMixedSource.cnotPeer t) (fun i => NativeScalarCpu.cnotOwner c.val t.val i.val)) mem
  | .swap a b _ => (List.finRange (2^n)).foldl
    (pairStore (CpuMixedSource.swapPeer a b) (fun i => NativeScalarCpu.swapOwner a.val b.val i.val)) mem

theorem owned_stores_read_ideal (g : PermutationGate n) (mem : Basis n → V) :
    ownedStores g mem = fun i => mem (perm g i) := by
  funext i
  cases g with
  | cnot c t distinct => exact CpuMixedSource.native_cnot c t distinct mem i
  | swap a b distinct => exact CpuMixedSource.native_swap a b distinct mem i

def indexed (mem : Basis n → Cell A) : State A :=
  (List.finRange (2^n)).map fun i => (i.val, mem i)

def idealGate (u : JointMeasurement.State) (g : PermutationGate n) : JointMeasurement.State :=
  fun i => if valid : i < 2^n then u (perm g ⟨i,valid⟩).val else u i

def idealBlock (block : List (PermutationGate n)) (u : JointMeasurement.State) :
    JointMeasurement.State := block.foldl idealGate u

theorem ideal_block_scales (block : List (PermutationGate n)) (c : Rat)
    (u : JointMeasurement.State) :
    idealBlock block (scale c u) = scale c (idealBlock block u) := by
  induction block generalizing u with
  | nil => rfl
  | cons g rest ih =>
    have head : idealGate (scale c u) g = scale c (idealGate u g) := by
      funext i
      by_cases inside : i < 2^n <;> simp [idealGate, scale, inside]
    simp only [idealBlock, List.foldl_cons] at *
    rw [head, ih]

-- The admitted ordinary Rust callback consumes the passed two planes and
-- has the checked live f32/f64 slice-swap effect on success. It can fail:
-- no gate is assumed to be applied on an error. The generated CPU visit
-- order and the selected ordinary call are checked independently.
def GateStores (base : Ops (PermutationGate n) (State A) E) : Prop :=
  ∀ g mem out, base.gate (indexed mem) g = .ok out → out = indexed (ownedStores g mem)

def decodeCell (f : Binary64) (plane : Plane A) (cell : Cell A) : Option Amplitude := do
  let re ← f.decode (plane.promote cell.1)
  let im ← f.decode (plane.promote cell.2)
  pure (re, im)

def Matches (f : Binary64) (plane : Plane A) (mem : Basis n → Cell A)
    (u : JointMeasurement.State) : Prop := ∀ i, decodeCell f plane (mem i) = some (u i.val)

theorem represented_block_stays_on_same_planes
    (base : Ops (PermutationGate n) (State A) E) (stores : GateStores base)
    (f : Binary64) (plane : Plane A) (block : List (PermutationGate n))
    (mem : Basis n → Cell A) (u : JointMeasurement.State) (before : Matches f plane mem u)
    (after : State A) (ran : block.foldlM base.gate (indexed mem) = .ok after) :
    ∃ returned : Basis n → Cell A,
      after = indexed returned ∧ Matches f plane returned (idealBlock block u) := by
  induction block generalizing mem u with
  | nil =>
    exact ⟨mem, (Except.ok.inj ran).symm, before⟩
  | cons g rest ih =>
    cases gate : base.gate (indexed mem) g with
    | error e => simp [List.foldlM_cons, gate, Bind.bind, Except.bind] at ran
    | ok result =>
      have bound := stores g mem result gate
      have pass : Matches f plane (ownedStores g mem) (idealGate u g) := by
        intro basis
        rw [owned_stores_read_ideal]
        simpa [idealGate, basis.isLt] using before (perm g basis)
      rw [List.foldlM_cons, gate] at ran
      change rest.foldlM base.gate result = .ok after at ran
      rw [bound] at ran
      exact ih (ownedStores g mem) (idealGate u g) pass ran

def collapseFactor (f : Binary64) (plane : Plane A) (wide : Bool) (state : State A)
    (targets : List Nat) (selected : Nat) : Word :=
  sourceScale f wide (selectedNorm f plane state targets selected)

def scaledCell (f : Binary64) (plane : Plane A) (factor : Word) (cell : Cell A) : Cell A :=
  (plane.store (f.mul (plane.promote cell.1) factor),
    plane.store (f.mul (plane.promote cell.2) factor))

def projectedMem (f : Binary64) (plane : Plane A) (wide : Bool) (mem : Basis n → Cell A)
    (targets : List Nat) (selected : Nat) (i : Basis n) : Cell A :=
  if Measurement.pack i.val targets = selected then
    scaledCell f plane (collapseFactor f plane wide (indexed mem) targets selected) (mem i)
  else (plane.zero, plane.zero)

theorem observed_collapse_has_source_lanes
    (f : Binary64) (plane : Plane A) (wide : Bool) (mem : Basis n → Cell A)
    (targets : List Nat) (selected : Nat) (out : State A)
    (accepted : collapse f plane wide (indexed mem) targets selected = .ok out) :
    out = indexed (projectedMem f plane wide mem targets selected) := by
  have unfolded := norm_is_ordered_fold f plane (indexed mem) targets selected
  unfold collapse at accepted
  dsimp only at accepted
  rw [← unfolded] at accepted
  by_cases a : normRejected f (selectedNorm f plane (indexed mem) targets selected) = true
  · simp [a] at accepted
  · have row := (Except.ok.inj (by simpa only [ite_eq_right a] using accepted)).symm
    rw [row]
    simp only [indexed, projectedMem, collapseFactor, scaledCell, List.map_map,
      beq_iff_eq]
    rfl

def onFiber (targets : List Nat) (outcome : Nat) : Nat → Bool :=
  fun i => Measurement.pack i targets == outcome

private theorem decode_projected
    (f : Binary64) (plane : Plane A) (wide : Bool) (mem : Basis n → Cell A)
    (u : JointMeasurement.State) (targets : List Nat) (selected : Nat) (c : Rat)
    (zero : decodeCell f plane (plane.zero, plane.zero) = some (0,0))
    (representedInput : Matches f plane mem u)
    (store : ∀ i value, Measurement.pack i.val targets = selected →
      decodeCell f plane (mem i) = some value →
      decodeCell f plane (scaledCell f plane (collapseFactor f plane wide (indexed mem) targets selected)
        (mem i)) = some (c * value.1, c * value.2)) :
    Matches f plane (projectedMem f plane wide mem targets selected)
      (scale c (project (onFiber targets selected) u)) := by
  intro i
  by_cases keep : Measurement.pack i.val targets = selected
  · simpa [projectedMem, onFiber, project, scale, keep] using store i (u i.val) keep (representedInput i)
  · simpa [projectedMem, onFiber, project, scale, keep, Rat.mul_zero] using zero

private def modSquare (a : Amplitude) : Rat :=
  a.1*a.1 + a.2*a.2

def basisOf (n : Nat) : List Nat := (List.finRange (2^n)).map Fin.val

-- Local numerical premise only: each reached square-sum and each reached
-- addition has exactly represented operands and result. The premise does
-- not supply the whole bin or assert that a selector returns an ideal draw.
def ExactBinSteps (f : Binary64) (plane : Plane A) (mem : Basis n → Cell A)
    (targets : List Nat) (bin : Nat) : Prop :=
  (∀ (i : Basis n) value, Measurement.pack i.val targets = bin →
    decodeCell f plane (mem i) = some value →
    f.decode (contribution f plane (mem i)) = some (modSquare value)) ∧
  (∀ pre x y (i : Basis n), Measurement.pack i.val targets = bin → f.decode pre = some x →
    f.decode (contribution f plane (mem i)) = some y →
    f.decode (f.add pre (contribution f plane (mem i))) = some (x + y))

theorem decoded_second_bin
    (f : Binary64) (plane : Plane A) (mem : Basis n → Cell A) (read : JointMeasurement.State)
    (targets : List Nat) (bin count : Nat) (fit : bin < count) (zero : f.decode (0#64) = some 0)
    (refined : Matches f plane mem read) (exactSteps : ExactBinSteps f plane mem targets bin) :
    ((bins f plane (indexed mem) targets count)[bin]?).bind f.decode =
      some (normOn (basisOf n) (project (onFiber targets bin) read)) := by
  rw [CpuCollapseSurvivor.source_bin_rows f plane targets (indexed mem) count bin fit]
  simp only [Option.bind_some]
  have exactPrefix (items : List (Basis n)) (word : Word) (acc : Rat)
      (decoded : f.decode word = some acc) :
      f.decode (((items.map fun i => (i.val, mem i)).filter
        (fun row => Measurement.pack row.1 targets == bin)).foldl
          (fun old row => f.add old (contribution f plane row.2)) word) =
      some (acc + normOn (items.map Fin.val) (project (onFiber targets bin) read)) := by
    induction items generalizing word acc with
    | nil => simpa [normOn, Rat.add_zero] using decoded
    | cons i rest ih =>
      by_cases keep : Measurement.pack i.val targets = bin
      · simp only [List.map_cons, List.filter_cons, beq_iff_eq, keep, ↓reduceIte, List.foldl_cons]
        rw [ih _ _ (exactSteps.2 word acc _ i keep decoded (exactSteps.1 i _ keep (refined i)))]
        simp [normOn, project, onFiber, keep, modSquare]; grind
      · simp only [List.map_cons, List.filter_cons, beq_iff_eq, keep, ↓reduceIte]
        rw [ih _ _ decoded]
        simp [normOn, project, onFiber, keep]
  simpa [indexed, CpuCollapseSurvivor.visits, basisOf, Rat.zero_add] using
    exactPrefix (List.finRange (2^n)) 0 0 zero

-- The exact-representation domain is per reached operation. Its two FP
-- fields constrain each concrete storage or add; neither assumes an
-- equal final state, a final sum, a returned branch, or an ideal sample.
structure ExactReached (f : Binary64) (plane : Plane A) (wide : Bool)
    (m : PairLayout) (block : List (PermutationGate n))
    (r : Reached (State A)) (initial : JointMeasurement.State) (factor : Rat) where
  memory : Basis n → Cell A
  sameInput : r.input = indexed memory
  storedInput : Matches f plane memory initial
  zeroCell : decodeCell f plane (plane.zero, plane.zero) = some (0,0)
  firstStore : ∀ i value, Measurement.pack i.val m.firstTargets = r.first →
    decodeCell f plane (memory i) = some value →
    decodeCell f plane (scaledCell f plane
      (collapseFactor f plane wide (indexed memory) m.firstTargets r.first) (memory i)) =
      some (factor * value.1, factor * value.2)
  normalizer : factor*factor * normOn (basisOf n)
    (project (onFiber m.firstTargets r.first) initial) = 1
  secondFit : r.second < 2^m.secondTargets.length
  binZero : f.decode (0#64) = some 0
  binPrimitives : ∀ reached : Basis n → Cell A, r.afterBlock = indexed reached →
    ExactBinSteps f plane reached m.secondTargets r.second

-- Successful represented selection proves the width and scratch checks took
-- their accepted branches. The source passes its entire ordered vector to
-- the selector; neither one-positive support nor an ideal draw is needed.
private theorem selected_from_ordered_bins
    (f : Binary64) (plane : Plane A) (state : State A) (targets : List Nat)
    (scratch : Nat) (seed next : Cursor) (picked : Nat)
    (drew : sample f plane state targets scratch seed = (.ok picked, next)) :
    selector f (bins f plane state targets (2^targets.length)) seed = (.ok picked, next) ∧
    next = sourceAdvance seed := by
  unfold sample at drew
  split at drew
  · simp at drew
  split at drew
  · simp at drew
  refine ⟨drew, ?_⟩
  simpa only [drew] using selector_drawn_once f _ seed picked (congrArg Prod.fst drew)

open CpuCollapseSurvivor in
theorem source_reached_joint_mass (wide : Bool) (widen : BitVec 32 → Word)
    (narrow : Word → BitVec 32) (f : Binary64)
    (base : Ops (PermutationGate n) (State (PlaneStorage wide)) E)
    (stores : GateStores base) (scratch : Nat) (err : Fault → E)
    (m : PairLayout) (block : List (PermutationGate n)) (seed : Cursor)
    (r : Reached (State (PlaneStorage wide))) (initial : JointMeasurement.State) (factor : Rat)
    (writer : Writes base)
    (reached : trial (represented base f (measuredPlane wide widen narrow) wide scratch err) m block seed = .ok r)
    (domain : ExactReached f (measuredPlane wide widen narrow) wide m block r initial factor) :
    let plane := measuredPlane wide widen narrow
    let secondBins := bins f plane r.afterBlock m.secondTargets (2^m.secondTargets.length)
    let selectedMass := (secondBins[r.second]?).bind f.decode
    sourceKey 0 0 r.updated = sourceKey 0 0 (encode m r.initial r.first r.second) ∧
    -- The first factor is ideal mass, not a decoded first runtime bin.
    (selectedMass.map (fun b => normOn (basisOf n)
      (project (onFiber m.firstTargets r.first) initial) * b)) =
      some (joint (basisOf n) (onFiber m.firstTargets r.first)
        (onFiber m.secondTargets r.second) (idealBlock block) initial) ∧
    (∃ nextCursor final,
      sample f plane r.input m.firstTargets scratch seed = (.ok r.first, nextCursor) ∧
      selector f secondBins nextCursor = (.ok r.second, r.cursor) ∧
      r.cursor = sourceAdvance nextCursor ∧
      collapse f plane wide r.afterBlock m.secondTargets r.second = .ok final) := by
  dsimp only
  let plane := measuredPlane wide widen narrow
  let ops := represented base f plane wide scratch err
  have observed := observed_trial ops m block seed r reached
  obtain ⟨_, _, firstCollapse, blockRun, nextCursor, _, final, firstPicked, _, picked, secondCollapse, _⟩ := observed
  have exactCollapse (input : State (PlaneStorage wide)) (targets : List Nat) (i : Nat)
      (out : State (PlaneStorage wide)) (h : ops.collapse input targets i = .ok out) :
      collapse f plane wide input targets i = .ok out := by
    cases source : collapse f plane wide input targets i with
    | error why => simp [ops, represented, source] at h
    | ok state => simpa [ops, represented, source] using h
  have fromFirst := exactCollapse r.input m.firstTargets r.first r.projected firstCollapse
  rw [domain.sameInput] at fromFirst
  have stored := observed_collapse_has_source_lanes f plane wide domain.memory
    m.firstTargets r.first r.projected fromFirst
  have afterProject := decode_projected f plane wide domain.memory initial m.firstTargets r.first
    factor domain.zeroCell domain.storedInput domain.firstStore
  change block.foldlM base.gate r.projected = .ok r.afterBlock at blockRun
  have built : block.foldlM base.gate
      (indexed (projectedMem f plane wide domain.memory m.firstTargets r.first)) = .ok r.afterBlock := by
    simpa only [stored] using blockRun
  obtain ⟨returned, sameReturned, afterFaithful⟩ := represented_block_stays_on_same_planes base stores f plane block
    _ _ afterProject r.afterBlock built
  have phys := decoded_second_bin f plane returned
    (idealBlock block (scale factor (project (onFiber m.firstTargets r.first) initial)))
    m.secondTargets r.second (2^m.secondTargets.length)
    domain.secondFit domain.binZero afterFaithful (domain.binPrimitives returned sameReturned)
  have fromSelect (state : State (PlaneStorage wide)) (targets : List Nat) (before after : Cursor)
      (choice : Nat) (h : ops.select state targets before = .ok (choice, after)) :
      sample f plane state targets scratch before = (.ok choice, after) := by
    rcases source : sample f plane state targets scratch before with ⟨pickedOut, cursor⟩
    cases pickedOut with
    | error why => simp [ops, represented, source] at h
    | ok a => simpa [ops, represented, source] using h
  obtain ⟨selected, advanced⟩ := selected_from_ordered_bins f plane r.afterBlock m.secondTargets
    scratch nextCursor r.cursor r.second (fromSelect _ _ _ _ _ picked)
  refine ⟨congrArg (sourceKey 0 0) (trial_owns_key ops m block writer seed r reached), ?_,
    nextCursor, final, fromSelect _ _ _ _ _ firstPicked, selected, advanced,
    exactCollapse r.afterBlock m.secondTargets r.second final secondCollapse⟩
  rw [sameReturned, phys, Option.map_some,
    JointMeasurement.normalized_branch_gives_joint _ _ _ _ _ _
      (ideal_block_scales block) domain.normalizer]

open CpuCollapseSurvivor in
example (wide : Bool) (widen : BitVec 32 → Word)
    (narrow : Word → BitVec 32) (f : Binary64)
    (base : Ops (PermutationGate n) (State (PlaneStorage wide)) E)
    (stores : GateStores base) (scratch : Nat) (err : Fault → E)
    (m : PairLayout) (block : List (PermutationGate n)) (seed : Cursor)
    (r : Reached (State (PlaneStorage wide))) (initial : JointMeasurement.State) (factor : Rat)
    (writer : Writes base)
    (reached : trial (represented base f (measuredPlane wide widen narrow) wide scratch err) m block seed = .ok r)
    (domain : ExactReached f (measuredPlane wide widen narrow) wide m block r initial factor) :
    let plane := measuredPlane wide widen narrow
    let secondBins := bins f plane r.afterBlock m.secondTargets (2^m.secondTargets.length)
    let selectedMass := (secondBins[r.second]?).bind f.decode
    sourceKey 0 0 r.updated = sourceKey 0 0 (encode m r.initial r.first r.second) ∧
    -- The first factor is ideal mass, not a decoded first runtime bin.
    (selectedMass.map (fun b => normOn (basisOf n)
      (project (onFiber m.firstTargets r.first) initial) * b)) =
      some (joint (basisOf n) (onFiber m.firstTargets r.first)
        (onFiber m.secondTargets r.second) (idealBlock block) initial) ∧
    (∃ nextCursor final,
      sample f plane r.input m.firstTargets scratch seed = (.ok r.first, nextCursor) ∧
      selector f secondBins nextCursor = (.ok r.second, r.cursor) ∧
      r.cursor = sourceAdvance nextCursor ∧
      collapse f plane wide r.afterBlock m.secondTargets r.second = .ok final) :=
  source_reached_joint_mass wide widen narrow f base stores scratch err m block seed r initial
    factor writer reached domain

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for endpoint in [``source_reached_joint_mass, ``represented_block_stays_on_same_planes,
      ``observed_collapse_has_source_lanes, ``decoded_second_bin, ``selected_from_ordered_bins] do
    let extra := (← Lean.collectAxioms endpoint).filter (fun ax => !allowed.contains ax)
    unless extra.isEmpty do
      Lean.throwError m!"unexpected joint-mass axiom in {endpoint}: {extra.toList}"
  Lean.logInfo "CPU joint mass: same observed pair, source permutation, ordered second selection and full key"

end CpuJointMass
