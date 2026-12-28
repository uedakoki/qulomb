namespace PreparedGpuAction

open PauliReduction PreparedGpuPauli PreparedGpuZ PreparedEgress PreparedOwnership
open RetainedCpuPauli (Planes)

/-- Keep the association even when both buffers have identical lengths. -/
theorem launch_planes {A : Type} (real imag : A) :
    cudaGeneralPlanes real imag = (real, imag) := by
  rfl

-- The admitted public term contains distinct targets; [] is the identity
-- slot of a nonempty mixed operator. Upper bits are not discarded.
def admitted (word : Word) : Prop :=
  word.Pairwise (fun a b => a.2 ≠ b.2) ∧ ∀ fq ∈ word, fq.2 < 64

private abbrev Raw := Nat × Nat × Nat

private def tag : Factor → Nat
  | .x => 0
  | .y => 1
  | .z => 2

def step (_back : Backend) (m : Raw) (fq : Factor × Nat) : Raw :=
  gpuGeneralStep (tag fq.1) fq.2 m

def lower (back : Backend) (word : Word) : Raw :=
  word.foldl (step back) (0,0,0)

-- The checked launch passes low then high for each of the two masks,
-- and the general kernel restores the flip from those exact lanes.
def wire (m : Nat) : Nat := (low m).toNat ||| ((high m).toNat <<< 32)

private theorem wire_exact (m : Nat) (fits : m < 2^64) : wire m = m := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [wire, low, high, BitVec.toNat_ofNat, Nat.testBit_or, Nat.testBit_mod_two_pow,
    Nat.testBit_shiftLeft, Nat.testBit_shiftRight, ge_iff_le]
  by_cases h : i < 32
  · simp [h, show ¬32 ≤ i by omega]
  · by_cases b : i < 64
    · simp [h, show 32 ≤ i by omega, show i-32 < 32 by omega,
        show 32 + (i-32) = i by omega]
    · have zero := Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le fits
        (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 64 ≤ i)))
      simp [h, show ¬i-32 < 32 by omega, zero]

def laneOdd (i mask : Nat) : Bool := zKernelOdd (low i) (high i) (low mask) (high mask)

local instance : Std.Commutative (fun a b : Bool => a ^^ b) := ⟨Bool.xor_comm⟩
set_option maxRecDepth 5000 in
private theorem parity_linear (i a b : Nat) :
    laneOdd i (a ^^^ b) = (laneOdd i a ^^ laneOdd i b) := by
  have and_xor (s a b : Bool) : (s && (a ^^ b)) = ((s && a) ^^ (s && b)) := by
    cases s <;> rfl
  unfold laneOdd zKernelOdd
  simp only [low, high, BitVec.getLsbD_xor, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight,
    Nat.reduceAdd, BitVec.getLsbD_ofNat, Nat.testBit_shiftRight, Nat.testBit_xor,
    and_xor, Nat.reduceLT, decide_true, Bool.true_and]
  ac_rfl

private theorem fold_single_bit (xs : List Nat) (i q : Nat) (a : Bool) (unique : xs.Nodup) :
    xs.foldl (fun b j => b ^^ (i.testBit j && decide (q = j))) a =
      (a ^^ (i.testBit q && xs.contains q)) := by
  induction xs generalizing a with
  | nil => simp
  | cons j tail ih =>
    rw [List.foldl_cons, ih _ (List.nodup_cons.mp unique).2]
    by_cases h : q = j
    · subst j
      have notMem := (List.nodup_cons.mp unique).1
      simp [notMem]
    · simp [h]

private theorem parity_bit (i q : Nat) (qFits : q < 64) :
    laneOdd i (1 <<< q) = i.testBit q := by
  unfold laneOdd
  rw [PreparedGpuZ.kernel_parity]
  let bits := List.range 32
  have distinct : bits.Nodup := List.nodup_range
  have lower :
      xorBits (low i &&& low (1 <<< q)) =
        (i.testBit q && bits.contains q) := by
    unfold xorBits
    apply (PreparedGpuZ.fold_step_agrees bits false _ _ ?_).trans
    · simpa using fold_single_bit bits i q false distinct
    · intro a j hj
      have h : j < 32 := List.mem_range.mp hj
      simp [BitVec.getLsbD_and, PreparedGpuZ.low_bit _ _ h, Nat.one_shiftLeft,
        Nat.testBit_two_pow]
  have upper :
      xorBits (high i &&& high (1 <<< q)) =
        (i.testBit q && (bits.map (32+·)).contains q) := by
    have mapped := fold_single_bit (bits.map (32+·)) i q false
      (List.pairwise_map.mpr (distinct.imp (by intro a b hab h; omega)))
    rw [List.foldl_map] at mapped
    unfold xorBits
    apply (PreparedGpuZ.fold_step_agrees bits false _ _ ?_).trans
    · simpa using mapped
    · intro a j hj
      have h : j < 32 := List.mem_range.mp hj
      simp [BitVec.getLsbD_and, PreparedGpuZ.high_bit _ _ h, Nat.one_shiftLeft,
        Nat.testBit_two_pow]
  rw [lower, upper]
  by_cases small : q < 32
  · have no : q ∉ bits.map (32+·) := by
      intro h
      obtain ⟨j, _, h⟩ := List.mem_map.mp h
      omega
    simp [bits, small, no]
  · have yes : q ∈ bits.map (32+·) := List.mem_map.mpr
      ⟨q-32, List.mem_range.mpr (by omega), by omega⟩
    simp [bits, small, yes]

private theorem parity_zero (i : Nat) : laneOdd i 0 = false := by
  simp [laneOdd, zKernelOdd, low, high]

private theorem add_bit (m q : Nat) (clear : m.testBit q = false) :
    m ||| (1 <<< q) = m ^^^ (1 <<< q) := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_or, Nat.testBit_xor, Nat.one_shiftLeft, Nat.testBit_two_pow]
  by_cases h : q = i
  · subst i
    simp [clear]
  · simp [h]

private def view (i : Nat) (m : Raw) : Masks := ⟨m.1, laneOdd i m.2.1, m.2.2⟩

private theorem phase_matches (m : Masks) :
    gpuGeneralPhase (m.ys % 4) (sign m.odd) = phase m := by
  have bound : m.ys % 4 < 4 := Nat.mod_lt _ (by decide)
  have cases : m.ys % 4 = 0 ∨ m.ys % 4 = 1 ∨ m.ys % 4 = 2 ∨ m.ys % 4 = 3 := by omega
  rcases cases with h | h | h | h <;> simp [h, gpuGeneralPhase, sign, phase]

private theorem step_matches (back : Backend) (i : Nat) (m : Raw) (f : Factor) (q : Nat)
    (fits : q < 64) (flipClear : m.1.testBit q = false)
    (parityClear : m.2.1.testBit q = false) :
    view i (step back m (f,q)) = update i (view i m) (f,q) := by
  cases f <;>
    simp [step, tag, gpuGeneralStep, view, update, add_bit _ _ flipClear,
      add_bit _ _ parityClear, parity_linear, parity_bit _ _ fits]

private theorem clear_after (back : Backend) (m : Raw) (f : Factor) (q j : Nat)
    (different : q ≠ j) (flipClear : m.1.testBit j = false)
    (parityClear : m.2.1.testBit j = false) :
    (step back m (f,q)).1.testBit j = false ∧ (step back m (f,q)).2.1.testBit j = false := by
  cases f <;>
    simp [step, tag, gpuGeneralStep, Nat.testBit_or,
      Nat.one_shiftLeft, different, flipClear, parityClear]

private theorem fold_matches (back : Backend) (i : Nat) (m : Raw) (word : Word)
    (legal : admitted word)
    (clear : ∀ fq ∈ word, m.1.testBit fq.2 = false ∧ m.2.1.testBit fq.2 = false) :
    view i (word.foldl (step back) m) = word.foldl (update i) (view i m) := by
  induction word generalizing m with
  | nil => rfl
  | cons fq rest ih =>
    obtain ⟨f,q⟩ := fq
    obtain ⟨distinct, bounds⟩ := legal
    have h := clear (f,q) List.mem_cons_self
    have restDistinct := List.pairwise_cons.mp distinct
    simp only [List.foldl_cons]
    rw [ih _ ⟨restDistinct.2, fun a ha => bounds a (List.mem_cons_of_mem _ ha)⟩,
      step_matches back i m f q (bounds _ List.mem_cons_self) h.1 h.2]
    intro a ha
    have other := clear a (List.mem_cons_of_mem _ ha)
    exact clear_after back m f q a.2 (restDistinct.1 _ ha) other.1 other.2

private theorem flip_fits (back : Backend) (m : Raw) (word : Word)
    (start : m.1 < 2^64) (valid : ∀ fq ∈ word, fq.2 < 64) :
    (word.foldl (step back) m).1 < 2^64 := by
  induction word generalizing m with
  | nil => exact start
  | cons fq rest ih =>
    obtain ⟨f,q⟩ := fq
    have bit : 1 <<< q < 2^64 := by
      rw [Nat.one_shiftLeft]
      exact Nat.pow_lt_pow_right (by decide) (valid _ List.mem_cons_self)
    apply ih _ _ (fun a ha => valid a (List.mem_cons_of_mem _ ha))
    cases f <;>
      simp only [step, tag, gpuGeneralStep] <;>
      first | exact start | exact Nat.or_lt_two_pow start bit

-- This is the action at the active shared source kernel, not a supplied
-- per-term score. The same row yields both the flip and the phase.
def action (back : Backend) (word : Word) (i : Nat) : Nat × C :=
  let m := lower back word
  (gpuPauliTarget i (wire m.1), gpuGeneralPhase (m.2.2 % 4) (sign (laneOdd i m.2.1)))

private theorem projected_action (back : Backend) (word : Word) (i : Nat) (legal : admitted word) :
    action back word i = sourceAction word i := by
  have relation := fold_matches back i (0,0,0) word legal (by simp)
  have width := flip_fits back (0,0,0) word (by decide) legal.2
  change view i (lower back word) = _ at relation
  change (lower back word).1 < 2^64 at width
  rw [show view i (0,0,0) = zeroMasks by simp [view, zeroMasks, parity_zero]] at relation
  have phaseEq := phase_matches (view i (lower back word))
  unfold action sourceAction
  dsimp only
  rw [wire_exact _ width]
  change (gpuPauliTarget i (view i (lower back word)).flip, _) = _
  rw [show (gpuGeneralPhase ((lower back word).2.2 % 4)
      (sign (laneOdd i (lower back word).2.1))) = phase (view i (lower back word)) from phaseEq,
    relation]


theorem same_action (back : Backend) (word : Word) (i : Nat) (legal : admitted word) :
    action back word i = word.foldl (advance i) (i,(1,0)) := by
  rw [projected_action back word i legal]
  change finish i (word.foldl (update i) zeroMasks) = _
  simpa [PauliReduction.finish, zeroMasks, phase] using actions_agree i zeroMasks word

def leaf (back : Backend) (p : Planes) (word : Word) (i : Nat) : Rat :=
  let (target, factor) := action back word i
  sourceGpu (p.amplitude target) (p.amplitude i) factor

private theorem same_leaf (back : Backend) (p : Planes) (word : Word) (i : Nat)
    (legal : admitted word) : leaf back p word i = sourceLeaf p word i := by
  simp [leaf, sourceLeaf, projected_action, legal]

theorem same_planes (back : Backend) (p : Planes) (n i : Nat) (word : Word)
    (legal : admitted word) (re : p.re.length = 2^n) (im : p.im.length = 2^n)
    (lane : i < 2^n) (within : ∀ fq ∈ word, fq.2 < n) :
    let (target, factor) := action back word i
    ∃ (hr : target < p.re.length) (hi : target < p.im.length)
      (sr : i < p.re.length) (si : i < p.im.length),
      leaf back p word i = sourceGpu (p.re[target]'hr, p.im[target]'hi)
        (p.re[i]'sr, p.im[i]'si) factor := by
  rw [projected_action back word i legal, same_leaf back p word i legal]
  exact source_stored_operands n i p word re im lane within

-- Signed finite residuals remain hardware/primitive premises. Neither the
-- model's exact scalar nor the public error field certifies a float mode.
theorem actual_row_residual (back : Backend) (n : Nat) (p : Planes) (word : Word)
    (legal : admitted word) (leafResidual : Nat → Rat) (addError : Nat → Nat → Rat) :
    roundedRun back n (fun i => leaf back p word i + leafResidual i) addError =
      term p.amplitude (List.range (2^n)) word + ((List.range (2^n)).map leafResidual).sum +
        addResidual addError (referenceStrides n) := by
  simpa [same_leaf back p word _ legal] using
    finite_scalar_residual back p n word leafResidual addError

def score (back : Backend) (n : Nat) (p : Planes) (word : Word) : Rat :=
  run back n (leaf back p word)

def native {E : Type} (back : Backend) (n : Nat) (rows : List (Except E Word))
    (p : Planes) : PreparedCallTrace.Native E :=
  nativeReplyWith back (score back n) rows p

theorem scores_in_order {E : Type} (back : Backend) (n : Nat) (p : Planes)
    (words : List Word) (legal : ∀ w ∈ words, admitted w) :
    native (E := E) back n (words.map Except.ok) p =
      .committed (.ok (words.map (term p.amplitude (List.range (2^n))))) := by
  have evalEq :
      (words.map (Except.ok (ε := E))).map (Except.map (score back n p)) =
        (words.map Except.ok).map (Except.map (fun w => run back n (sourceLeaf p w))) := by
    simp only [List.map_map, Function.comp_def, Except.map]
    apply List.map_congr_left
    intro w hw
    congr 2
    unfold score
    congr 1
    funext i
    exact same_leaf back p w i (legal w hw)
  change (match readReplyWith (E := E) back (score back n p) (words.map Except.ok) with
    | .ok scores => PreparedCallTrace.Native.committed (.ok scores)
    | .error err => .rejected err) = _
  have nativeRead : readReplyWith (E := E) back (score back n p) (words.map Except.ok) =
      readReply back n p (words.map Except.ok) := by
    simp only [readReply, readReplyWith, PreparedGpuPauli.visits, evalEq]
  rw [nativeRead, returns_in_request_order]

theorem retained_mixed {E : Type} (back : Backend) (n limit key handle : Nat)
    (closedError badCount : E) (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes)
    (current : Planes) (immutable : stored handle = current)
    (words : List Word) (legal : ∀ w ∈ words, admitted w)
    (weights : List WeightedReduction.C) (shape : words.length = weights.length)
    (cleanup : Except E Unit) :
    PreparedCallTrace.invoke limit false closedError (.ok ()) ⟨some key, some handle⟩ key
      (.ok ()) (.ok handle) account stored (native back n (words.map Except.ok))
      weights badCount cleanup (.ok ()) =
    ⟨⟨some key, some handle⟩, [], .ok (WeightedReduction.reference
      (words.map fun word => (term current.amplitude (List.range (2^n)) word, (0 : Rat))) weights)⟩ := by
  have reply := scores_in_order (E := E) back n current words legal
  simpa only [Except.map, List.map_map, Function.comp_def] using
    PreparedCallTrace.immutable_hit limit closedError key handle (.ok ()) (.ok handle)
      account stored _ current current immutable rfl _ reply weights badCount cleanup
      (.ok ()) (by simpa using shape)

-- A required typed consumer uses the *source* action and reached public
-- callback, not merely their declared names or a pre-agreed native score.
example {E : Type} (back : Backend) (n limit key handle i : Nat)
    (closedError badCount failure : E) (account : Nat → PreparedAccounting.Owner)
    (stored : Nat → Planes) (current : Planes) (immutable : stored handle = current)
    (word : Word) (admit : admitted word) (words earlier : List Word)
    (legal : ∀ w ∈ words, admitted w) (tail : List (Except E Word))
    (weights : List WeightedReduction.C) (shape : words.length = weights.length)
    (cleanup wrap : Except E Unit) :
    action back word i = word.foldl (advance i) (i,(1,0)) ∧
    (PreparedCallTrace.invoke limit false closedError (.ok ()) ⟨some key, some handle⟩ key
        (.ok ()) (.ok handle) account stored (native back n (words.map Except.ok))
        weights badCount cleanup (.ok ())).value =
      .ok (WeightedReduction.reference
        (words.map fun word => (term current.amplitude (List.range (2^n)) word, (0 : Rat))) weights) ∧
    (let before : Slot := ⟨some key, some handle⟩
     let reached := native back n (earlier.map Except.ok ++ .error failure :: tail)
     let out := PreparedCallTrace.invoke limit false closedError (.ok ()) before key
       (.ok ()) (.ok handle) account stored reached weights badCount cleanup wrap
     out.slot = ⟨none, none⟩ ∧ out.value = .error failure ∧
       (PreparedCallTrace.borrow limit before (account handle) (reached (stored handle))
         weights badCount cleanup wrap).charged = 0) := by
  exact ⟨same_action back word i admit,
    congrArg PreparedCallTrace.PublicResult.value
      (retained_mixed back n limit key handle closedError badCount account stored current
        immutable words legal weights shape cleanup),
    public_first_failure back (score back n) limit key handle closedError account stored earlier
      failure badCount tail weights cleanup wrap⟩

example (back : Backend) (n i : Nat) (p : Planes) (word : Word)
    (legal : admitted word) (re : p.re.length = 2^n) (im : p.im.length = 2^n)
    (lane : i < 2^n) (within : ∀ fq ∈ word, fq.2 < n)
    (leafError : Nat → Rat) (addError : Nat → Nat → Rat) :
    (let (target, factor) := action back word i
     ∃ (hr : target < p.re.length) (hi : target < p.im.length)
       (sr : i < p.re.length) (si : i < p.im.length),
       leaf back p word i = sourceGpu (p.re[target]'hr, p.im[target]'hi)
         (p.re[i]'sr, p.im[i]'si) factor) ∧
    roundedRun back n (fun j => leaf back p word j + leafError j) addError =
      term p.amplitude (List.range (2^n)) word + ((List.range (2^n)).map leafError).sum +
        addResidual addError (referenceStrides n) := by
  exact ⟨same_planes back p n i word legal re im lane within,
    actual_row_residual back n p word legal leafError addError⟩

run_cmd do
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  for endpoint in #[``launch_planes, ``same_action, ``same_planes, ``actual_row_residual, ``retained_mixed,
      ``PreparedGpuPauli.public_first_failure] do
    let actual ← Lean.collectAxioms endpoint
    let extra := actual.filter (fun n => !allowed.contains n)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in mixed Pauli source endpoint {endpoint}: {extra.toList}"
  Lean.logInfo "Prepared general GPU Pauli source: typed actions and axiom allowlist checked"

end PreparedGpuAction
