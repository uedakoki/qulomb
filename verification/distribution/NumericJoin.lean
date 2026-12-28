import Normalize
import HostDraw
import CpuDensitySampler

namespace DistributionNoise
open GpuTrajectorySeeded
open TrajectoryNormalizationBound HostNorm NativeCpuKrausWeight CpuGrid

-- Rational enclosure of the ideal inverse norm. This certificate needs
-- neither an exact rational root nor a device-specific error threshold.
structure Bracket (m lo hi : ℚ) : Prop where
  positive : 0 < m
  lower : 0 ≤ lo
  upper : 0 ≤ hi
  left : m * lo^2 ≤ 1
  right : 1 ≤ m * hi^2

def laneError (out x lo hi : ℚ) := max |out-x*lo| |out-x*hi|

def error (out ideal : Cell ℚ) (lo hi : ℚ) :=
  max (laneError out.1 ideal.1 lo hi) (laneError out.2 ideal.2 lo hi)

variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

private theorem lane (out x lo hi : ℚ) (t : F) (l : ↑lo ≤ t) (h : t ≤ ↑hi) :
    |(out : F) - ↑x*t| ≤ ↑(laneError out x lo hi) := by
  simp only [laneError,Rat.cast_max,Rat.cast_abs,Rat.cast_sub,Rat.cast_mul]
  apply abs_le.mpr
  have a := abs_le.mp (le_max_left |(out : F)-↑x*↑lo| |(out : F)-↑x*↑hi|)
  have b := abs_le.mp (le_max_right |(out : F)-↑x*↑lo| |(out : F)-↑x*↑hi|)
  rcases le_total 0 (x : F) with pos|neg
  · exact ⟨b.1.trans (sub_le_sub_left (mul_le_mul_of_nonneg_left h pos) _),
      (sub_le_sub_left (mul_le_mul_of_nonneg_left l pos) _).trans a.2⟩
  · exact ⟨a.1.trans (sub_le_sub_left (mul_le_mul_of_nonpos_left l neg) _),
      (sub_le_sub_left (mul_le_mul_of_nonpos_left h neg) _).trans b.2⟩

-- Interpret the certificate in any ordered field containing the ideal scale,
-- including the reals. The unit equation is TrajectoryBatch.Local's reference.
theorem enclosed {m lo hi : ℚ} (bounds : Bracket m lo hi) (out ideal : Cell ℚ)
    (t : F) (pos : 0 < t) (unit : (m : F)*t^2 = 1) :
    close (↑(error out ideal lo hi) : F) (↑out.1,↑out.2) (↑ideal.1*t,↑ideal.2*t) := by
  have mp : (0 : F) < ↑m := by exact_mod_cast bounds.positive
  have l : (lo : F) ≤ t := by
    apply le_of_sq_le_sq _ pos.le
    apply le_of_mul_le_mul_left _ mp
    rw [unit]
    simpa only [sq,Rat.cast_mul,Rat.cast_one] using (Rat.cast_le (K := F)).mpr bounds.left
  have h : t ≤ (hi : F) := by
    apply le_of_sq_le_sq _ (by exact_mod_cast bounds.upper)
    apply le_of_mul_le_mul_left _ mp
    rw [unit]
    simpa only [sq,Rat.cast_mul,Rat.cast_one] using (Rat.cast_le (K := F)).mpr bounds.right
  rw [error,Rat.cast_max]
  exact ⟨(lane _ _ _ _ t l h).trans (le_max_left _ _),
    (lane _ _ _ _ t l h).trans (le_max_right _ _)⟩

-- Keep the actual preview alongside its integer scan code. Only the
-- represented operations are evaluated over rationals.
theorem channel (backend : Backend) (seed : Word) (ws : List ℚ) (code : ℚ → Nat)
    (r : Int → Int) (times : Nat → Nat → Nat) (root inv cast : ℚ → ℚ)
    (mul : ℚ → ℚ → ℚ) (remeasured : Nat → ℚ) (len i : Nat) (active : i < len)
    (scratch : Nat → Nat → Cell ℚ) (ideal : Nat → Cell ℚ) (mass : Nat → ℚ) :
    let metal := match backend with | .metal => true | .cuda => false
    let weights := ws.map code
    let add := fun x y : Nat => (r (↑x + ↑y)).toNat
    let total := if metal then weights.foldl add 0 else (reduce r (weights.map term)).toNat
    let next := specifiedDraw seed
    let picked := NativeHost.select metal r times weights seed
    let preview := fun j => ws[j]?.getD 0
    picked = (if total = 0 then (none,seed) else
      (HostScan.first ⟨metal,if metal then add else subtract r⟩ (times next.1 total) 0 weights
        <|> CursorLaw.lastPositive weights, next.2)) ∧
    ∀ j, picked.1 = some j → picked.2 = next.2 ∧
      (∀ lo hi, Bracket (mass j) lo hi →
      ∃ out, NativeHost.normalize root inv cast mul backend preview j (remeasured j)
        len i (scratch j) = some (i,out) ∧
        ∀ (K : Type) [Field K] [LinearOrder K] [IsStrictOrderedRing K] (t : K),
          0 < t → (mass j : K)*t^2 = 1 →
          close (↑(error out (ideal j) lo hi) : K) (↑out.1,↑out.2)
            (↑(ideal j).1*t,↑(ideal j).2*t)) ∧
      ∀ p q floor δ a mag : Rat, 0 < floor → floor ≤ p → floor ≤ q →
      NativeHost.denominator backend preview j (remeasured j) = q^2 →
      |p^2-q^2| ≤ δ → close a (scratch j i) (ideal j) →
      |(ideal j).1| ≤ mag ∧ |(ideal j).2| ≤ mag →
      let t := inv (root (q^2))
      let s := cast t
      let h := |s-t| + residual root inv true (q^2) q / q
      ∃ out, NativeHost.normalize root inv cast mul backend preview j (remeasured j)
        len i (scratch j) = some (i,out) ∧
        close (max (charge mul id s (scratch j i).1) (charge mul id s (scratch j i).2) +
          (h+1/floor)*a + mag*(h+δ/(2*floor^3))) out ((ideal j).1*(1/p),(ideal j).2*(1/p)) := by
  intro metal weights add total next picked preview
  have scan := CursorLaw.measurement_call metal r times weights seed
  refine ⟨scan, ?_⟩
  intro j selected
  constructor
  · have same : picked = (if total = 0 then (none,seed) else
        (HostScan.first ⟨metal,if metal then add else subtract r⟩ (times next.1 total) 0 weights
          <|> CursorLaw.lastPositive weights,next.2)) := scan
    rw [same] at selected ⊢
    by_cases zero : total = 0
    · simp [zero] at selected
    · simp [zero]
  constructor
  · intro lo hi bounds
    let s := cast (inv (root (NativeHost.denominator backend preview j (remeasured j))))
    refine ⟨(mul (scratch j i).1 s,mul (scratch j i).2 s), ?_, ?_⟩
    · simp [NativeHost.normalize,NativeTrajectory.normalize,active,s]
    · intro K _ _ _ t
      exact enclosed bounds _ _ t
  · intro p q floor δ a mag pos pf qf den mass action fits
    exact HostNorm.device root inv cast mul backend preview j (remeasured j)
      len i active (scratch j) (ideal j) pos pf qf den mass action fits

#print axioms enclosed
#print axioms channel

-- A terminal read after exactly n branch draws, including a rejected root.
-- The source tick and the next shot start are derived from the original seed.
theorem trajectory (seed : Word) (n depth : Nat) (cast read : Nat → Nat)
    (mul sub : Nat → Nat → Nat) :
    let branches := ticks sourceDraw n seed
    let terminal := NativeHost.gpu cast read mul sub depth branches.2
    let word := cursorAt seed (n+1)
    let node := (FiniteTree.walk read sub (fun q => mul (cast q) (read 1))
      (word.toNat / 2048) depth).1
    branches.1 = window seed 0 n ∧
    terminal = (if read 1 = 0 then none else some (node-2^depth), word) := by
  simp only [funext source_draw_eq]
  have h := ticks_window seed 0 n
  simp only [Nat.zero_add] at h
  rw [show ticks specifiedDraw n seed = _ from h]
  exact ⟨rfl, CursorLaw.gpu_call cast read mul sub depth (cursorAt seed n)⟩

open CpuDensitySampler DensityFactory SimulationError
variable {G X P M K E N R S : Type}

-- Normalize only the returned diagonal. No independent probability vector,
-- chosen sample or outgoing generator is supplied by the caller.
theorem density [CommSemiring R] (req : Req G X P) (hooks : Hooks G X P M K E N R)
    (cpu : Cpu G K R N) (host : Host E) (cap : Nat → Except E Unit)
    (shots : Nat) (pos : 0 < shots) (fits : cap shots = .ok ())
    (mode : req.mode = .standard) (fresh seed : S) (draw : HostDraw S E) :
    let h := attach hooks cpu host
    let out := retainedCall fresh draw seed (densityReady req h cap (.ok shots))
    DensityFactory.run req shots {h with draw := fun xs n => (draw seed xs n).2} = out.2.2 ∧
    match prepareFrame req h with
    | .error e => out = (seed,0,.error e)
    | .ok frame => match frame.probabilities with
      | none => out = (seed,0,.error h.missing)
      | some xs => match denominator host req.circuit req.precision xs with
        | .error e => out = (seed,0,.error e)
        | .ok t =>
          let ps := divided host xs t
          let next := draw seed ps shots
          out = (next.1,1,next.2.map (fun cs => Public.standard (TerminalPayload.sparseRows 0 cs))) ∧
          ∀ (target : Fin xs.length → Rat), (∀ i, 0 ≤ target i) → (∑ i, target i) = 1 →
            ∀ q e, Reduction host.round64 q (∑ i, xs.get i) t e → e < ∑ i, xs.get i →
            let y := fun i : Fin xs.length => (ps[i.val]?).getD 0
            t * (∑ i, |y i - target i|) ≤ (∑ i, |t * y i - xs.get i|) +
              2 * (∑ i, |xs.get i - target i|) + e := by
  intro h out
  have ready : densityReady req h cap (.ok shots) =
      (prepareFrame req h).bind (fun f => match f.probabilities with
        | none => .error h.missing
        | some xs => (denominator host req.circuit req.precision xs).map
            fun t => some (divided host xs t, shots)) := by
    simp only [densityReady, readyToDraw, ActualDensityFactory.sourceShotValidation,
      Nat.ne_of_gt pos, ↓reduceIte, fits, Bind.bind, Except.bind, pure, Except.pure]
    cases prepareFrame req h with
    | error => rfl
    | ok f =>
      simp only
      cases f.probabilities with
      | none => rfl
      | some xs =>
        simp only [h,attach,CpuDensitySampler.normalize,Except.map]
        cases denominator host req.circuit req.precision xs <;> rfl
  unfold out
  rw [ready]
  constructor
  · have same : prepareFrame req {h with draw := fun xs n => (draw seed xs n).2} =
        prepareFrame req h := rfl
    simp only [DensityFactory.run,Nat.ne_of_gt pos,↓reduceIte,same,Bind.bind,Except.bind]
    cases prepareFrame req h with
    | error => rfl
    | ok f =>
      simp only [deliver,mode,Bind.bind,Except.bind]
      cases f.probabilities with
      | none => rfl
      | some xs =>
        simp only [h,attach,CpuDensitySampler.normalize,Except.map]
        cases denominator host req.circuit req.precision xs with
        | error => rfl
        | ok t =>
          simp only [retainedCall,ActualDensityFactory.sourceRetainsRng,↓reduceIte]
          cases (draw seed (divided host xs t) shots).2 <;> rfl
  cases prepareFrame req h with
  | error => rfl
  | ok f =>
    simp only [Except.bind]
    cases f.probabilities with
    | none => rfl
    | some xs =>
      simp only
      cases hd : denominator host req.circuit req.precision xs with
      | error => rfl
      | ok t =>
        refine ⟨draw_return_is_retained fresh seed _ draw _ shots _ rfl, ?_⟩
        intro target nn unit q e tree room
        obtain ⟨ps,hps,bound⟩ := normalized host req.circuit req.precision xs t hd
          target nn unit (positive_total tree room)
        simp only [CpuDensitySampler.normalize,hd,Except.map,Except.ok.injEq] at hps
        subst ps
        exact bound.trans (add_le_add_right (reduction_bound tree) _)

#print axioms trajectory
#print axioms density
end DistributionNoise

namespace DistributionNoise
open CpuDensitySampler DensityFactory
variable {G X P M K E N R S : Type}

-- Recover the executed request (including the represented initial state,
-- placement order and memory limit) from the public call. No supplied groups,
-- copy results or successful admission are needed for this identity.
theorem cpu_frame [CommSemiring R] (r : Req G X P) (h : Hooks G X P M K E N R)
    (cpu : Cpu G K R N) (host : Host E) (backend : r.device = .cpu) :
    prepareFrame r (attach h cpu host) = (do
      h.quota r
      let lookup ← h.materialize r
      let rows := materialized r.placements lookup
      let (state,limit) ← h.prepare r (initial r.input) rows
      let owners ← rows.mapM fun row => (h.copy row.2.2).map (row.2.1, ·)
      let q := native r state ((borrow rows owners).filterMap id) limit
      h.validate q
      (result cpu q (scan q)).mapError h.publicError) := by
  have endPoint (q : Native G K) :
      nativeFrame r.device q (attach h cpu host).cpu (attach h cpu host).metal
        (attach h cpu host).cuda (attach h cpu host).finish = result cpu q (scan q) := by
    rw [backend,← read_current,← current]
    rfl
  unfold prepareFrame
  simp only [endPoint, same_borrowed_planes]
  rfl

-- Ideal output is a weighted sparse diagonal, never a multinomial draw.
-- Standard output uses the retained generator and only needs the upstream
-- shape/mass contract for a draw that actually returns counts.
theorem delivered [CommSemiring R] (r : Req G X P) (h : Hooks G X P M K E N R)
    (cpu : Cpu G K R N) (host : Host E) (shots : Nat) (seed : S) (draw : HostDraw S E)
    (mode : r.mode = .standard ∨ r.mode = .ideal) :
    let actual := {host with draw := fun ps n => (draw seed ps n).2}
    let calls := attach h cpu actual
    let frame := prepareFrame r calls
    let out := DensityFactory.run r shots calls
    if shots = 0 then ∃ empty, DensityFactory.zero r.mode = some empty ∧ out = .ok empty
    else (r.mode = .standard → DrawOK actual shots (beforeDraw r actual id h.missing frame)) →
      Outcome r shots actual id h.missing frame out := by
  intro actual calls frame out
  split
  next zero =>
    subst shots
    rcases mode with m|m <;> simp [out,DensityFactory.run,m,DensityFactory.zero,Pure.pure,Except.pure]
  next pos =>
    intro shape
    have law := terminal r shots actual id h.missing h.weighted frame mode (by omega) shape
    unfold out DensityFactory.run
    simp only [pos,↓reduceIte,Bind.bind,Except.bind]
    unfold frame at law ⊢
    cases hf : prepareFrame r calls <;> rw [hf] at law <;> exact law

#print axioms cpu_frame
#print axioms delivered
end DistributionNoise
