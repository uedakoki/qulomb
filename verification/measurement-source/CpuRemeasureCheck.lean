import CpuRemeasure
import Lean.Util.CollectAxioms

open CpuCollapseSurvivor CpuMeasurementCallback CpuShotTrace

-- These are the extracted select/collapse/write paths for both CPU
-- precisions; the external binary64 primitives are not Aeneas's floats.
example : measure32Phases = [.select, .collapse, .write] ∧
    measure64Phases = [.select, .collapse, .write] :=
  ⟨source_handoffs.2.2.2.1, source_handoffs.2.2.2.2.1⟩

example (widen : BitVec 32 → Word) (narrow : Word → BitVec 32) :
    measuredPlane false widen narrow = plane32 widen narrow ∧
    measuredPlane true widen narrow = plane64 := ⟨rfl,rfl⟩

private def sourceStored (f : Binary64) (plane : Plane A) (wide : Bool)
    (state : State A) (targets : List Nat) (i : Nat) (a : A) : A :=
  plane.store (f.mul (plane.promote a) (sourceScale f wide (selectedNorm f plane state targets i)))

private def replayPlanes (f : Binary64) (plane : Plane A) (wide : Bool)
    (state : State A) (first : List Nat) (i : Nat) : State A :=
  let store := sourceStored f plane wide state first i
  CpuMultiTarget.collapse (plane.zero,plane.zero) (fun cell => (store cell.1,store cell.2)) first i state

private def normOperands (f : Binary64) (round : Int → Int) (unit : Rat)
    (s : Word × Word) (v : Accumulation.Sum) (p : Word) (n : Int) : Prop :=
  let decoded := fun word (value : Int) => f.decode word = some (unit * (value : Rat))
  let next := f.add s.1 p
  let nextValue := round (v.main+n)
  let large := f.le (mag p) (mag s.1)
  let big := if large then s.1 else p
  let small := if large then p else s.1
  let bigValue := if large then v.main else n
  let smallValue := if large then n else v.main
  let delta := f.sub big next
  let deltaValue := round (bigValue-nextValue)
  let residue := f.add delta small
  let residueValue := round (deltaValue+smallValue)
  decoded p n ∧
    large = decide (v.main.natAbs ≥ n.natAbs) ∧
    (decoded s.1 v.main → decoded p n → decoded next nextValue) ∧
    (decoded big bigValue → decoded next nextValue → decoded delta deltaValue) ∧
    (decoded delta deltaValue → decoded small smallValue → decoded residue residueValue) ∧
    (decoded s.2 v.correction → decoded residue residueValue →
      decoded (f.add s.2 residue) (round (v.correction+residueValue)))

local notation "R64" => Close (SelectedScale.p2 (-53)) (SelectedScale.p2 (-1075))
local notation "R32" => Close (SelectedScale.p2 (-24)) (SelectedScale.p2 (-150))

-- The consumer owns the input types and the observable result. In
-- particular it never receives an already built ReplayInput to unpack.
example {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (wide : Bool) (widen : BitVec 32 → Word) (narrow : Word → BitVec 32)
    (base : Ops G (State (PlaneStorage wide)) E) (f : Binary64) (scratch : Nat) (err : Fault → E)
    (round : Int → Int) (roundProduct : Rat → Int) (weight : Cell (PlaneStorage wide) → Int)
    (unit : Rat) (read : Word → F) (mul64 narrow32 square : F → F) (plus : F → F → F)
    (prepare : List G) (initial state : State (PlaneStorage wide))
    (first replay dest again : List Nat) (limbs shots : Nat) (seed : Cursor)
    (add : ∀ a b : Int, 0 ≤ a → 0 ≤ b →
      0 ≤ round (a+b) ∧ (0 < round (a+b) ↔ 0 < a ∨ 0 < b))
    (nonnegative : ∀ cell, 0 ≤ weight cell)
    (zeroWeight : let p := measuredPlane wide widen narrow; weight (p.zero,p.zero) = 0)
    (unitPositive : 0 < unit) (same : ∀ t, t ∈ first ↔ t ∈ replay)
    (support : ∃ row ∈ state, 0 < weight row.2)
    (words : base.newWords = .ok (List.replicate limbs 0))
    (allocate : base.newState = .ok initial)
    (gated : prepare.foldlM base.gate initial = .ok state)
    (selectFirst : ∀ s i, CpuMultiTarget.pick round roundProduct s
        (CpuMultiTarget.bins round weight first state) = some i →
      (represented base f (measuredPlane wide widen narrow) wide scratch err).select
        state first s = .ok (i,sourceAdvance s))
    (firstRows : ∀ i, 0 < CpuMultiTarget.binWeight round weight first i state →
      let plane := measuredPlane wide widen narrow
      let selected := state.filter (fun row => Measurement.pack row.1 first == i)
      let norm := selectedNorm f plane state first i
      let scale := sourceScale f wide norm
      let store := sourceStored f plane wide state first i
      let rowData := fun (a : Cell (PlaneStorage wide)) =>
        (⟨read (plane.promote a.1),read (plane.promote a.2),read (contribution f plane a)⟩ : Row F)
      (∃ v : Rat, f.decode norm = some v ∧ read norm = (v : F)) ∧
      (∃ q : F, 0 < q ∧ q^2 = read norm) ∧
      SelectedScale.Positive64 (read norm) ∧
      (selected.length : F) ≤ SelectedScale.p2 64 ∧
      read norm ≤ (3/2) * ((selected.map (fun row => (rowData row.2).weight)).sum) ∧
      f.le norm tiny = decide (read norm ≤ SelectedScale.p2 (-1024)) ∧
      (tinyRoute wide (read norm) = false →
        let inv := f.div one norm
        R64 (1/read norm) (read inv) ∧
          ∃ root, 0 ≤ root ∧ root^2 = read inv ∧ R64 root (read (f.sqrt inv))) ∧
      (tinyRoute wide (read norm) = true →
        let root := f.sqrt norm
        (∃ q, 0 ≤ q ∧ q^2 = read norm ∧ R64 q (read root)) ∧
          R64 (1/read root) (read (f.div one root))) ∧
      (∀ row ∈ selected, RoundedRow (rowData row.2)) ∧
      (∀ row ∈ selected, ∀ a ∈ [row.2.1,row.2.2],
        let x := read (plane.promote a)
        let mult := f.mul (plane.promote a) scale
        let back := plane.promote (plane.store mult)
        let sq := f.mul back back
        read mult = mul64 x ∧ R64 (x*read scale) (read mult) ∧
          (wide = false → R32 (read mult) (narrow32 (read mult))) ∧
          read back = stored wide narrow32 (read mult) ∧ read sq = square (read back) ∧
          R64 ((read back)^2) (read sq) ∧ ZeroCompetitor ((read back)^2) (read sq)) ∧
      (∀ row ∈ selected,
        let after := (store row.2.1,store row.2.2)
        let a := plane.promote after.1
        let b := plane.promote after.2
        let word := contribution f plane after
        let x := read (f.mul a a)
        let y := read (f.mul b b)
        read word = plus x y ∧ R64 (x+y) (read word) ∧
          (∃ v : Rat, f.decode word = some v ∧ read word = (v : F)) ∧
          f.decode word = some (unit * (weight after : Rat))))
    (width : replay.length < 64) (room : 2^replay.length ≤ scratch)
    (zero : f.decode (0#64) = some 0)
    (primitives : ∀ p, (∃ v, f.decode p = some v ∧ 0 < v) →
      f.add (0#64) (0#64) = 0#64 ∧ f.add (0#64) p = p ∧ f.add p (0#64) = p ∧
      f.sub (0#64) (0#64) = 0#64 ∧ f.sub p p = 0#64 ∧
      f.le (mag (0#64)) (mag p) = true ∧ f.le (mag p) (mag (0#64)) = false ∧
      f.lt (0#64) (0#64) = false ∧ f.lt (0#64) p = true)
    (replayBins : ∀ i, 0 < CpuMultiTarget.binWeight round weight first i state →
      ∀ j, j < 2^replay.length →
        let plane := measuredPlane wide widen narrow
        let rows := (replayPlanes f plane wide state first i).filter
          (fun row => Measurement.pack row.1 replay == j)
        ∀ pre row rest, rows = pre ++ row :: rest →
          let w := pre.foldl (fun n r => f.add n (contribution f plane r.2)) 0
          let n := pre.foldl (fun x r => round (x+weight r.2)) 0
          let next := f.add w (contribution f plane row.2)
          let n' := round (n+weight row.2)
          f.decode w = some (unit * (n : Rat)) →
            f.decode next = some (unit * (n' : Rat)) ∧ (n' = 0 → next = (0#64)))
    (writer : ∀ i, 0 < CpuMultiTarget.binWeight round weight first i state →
      let before := CpuMultiTarget.keyAfter (List.replicate limbs 0) dest i
      base.write (List.replicate limbs 0) dest i = .ok before ∧
        base.write before again (CpuMultiTarget.reorder first i replay) =
          .ok (CpuMultiTarget.keyAfter before again (CpuMultiTarget.reorder first i replay)))
    (publish :
      let pick := fun s =>
        (CpuMultiTarget.pick round roundProduct s (CpuMultiTarget.bins round weight first state)).getD 0
      let key := fun s => CpuMultiTarget.predictKey limbs dest again first replay (pick s)
      (∀ prior s, prior.length < shots → (∀ k ∈ prior, ∃ old, k = key old) →
        base.commit (ShotHistogram.aggregate prior) (key s) = .ok ()) ∧
      base.validate (ShotHistogram.aggregate (CpuMultiTarget.keys key shots seed)) = .ok ())
    (replayMargin : ∀ i, 0 < CpuMultiTarget.binWeight round weight first i state →
      let plane := measuredPlane wide widen narrow
      let kept := replayPlanes f plane wide state first i
      ∃ (readRow : Cell (PlaneStorage wide) → Accumulation.Contribution) (last : Int),
        let chosen := CpuMultiTarget.reorder first i replay
        let rows := (kept.filter (fun row => Measurement.pack row.1 replay == chosen)).map
          (fun row => (contribution f plane row.2, readRow row.2))
        let terms := rows.map Prod.snd
        let out := rows.foldl (fun s row => update f s row.1) (0, 0)
        let expected := terms.foldl (Accumulation.sourceStep round) ⟨0, 0⟩
        (∀ pre term rest, rows = pre ++ term :: rest →
          normOperands f round unit (pre.foldl (fun s row => update f s row.1) (0, 0))
            ((pre.map Prod.snd).foldl (Accumulation.sourceStep round) ⟨0,0⟩) term.1 term.2.stored) ∧
        (f.decode out.1 = some (unit * (expected.main : Rat)) →
          f.decode out.2 = some (unit * (expected.correction : Rat)) →
          f.decode (f.add out.1 out.2) = some (unit * (round (expected.main + expected.correction) : Rat))) ∧
        Accumulation.traceBound round terms ⟨0, 0⟩ ∧
        MeasurementRoundoff.within (Accumulation.sourceFinish round expected)
          (expected.main + expected.correction) last ∧
        Accumulation.errorTotal terms + last < Accumulation.exactTotal terms) :
    let pick := fun s =>
      (CpuMultiTarget.pick round roundProduct s (CpuMultiTarget.bins round weight first state)).getD 0
    let key := fun s => CpuMultiTarget.predictKey limbs dest again first replay (pick s)
    (run (represented base f (measuredPlane wide widen narrow) wide scratch err)
      (CpuMultiTarget.circuit prepare first replay dest again) shots [] seed).map
      (List.map ActualHistogram.encodeRow) =
      .ok (ShotHistogram.aggregate (List.map (sourceKey 0 0) (CpuMultiTarget.keys key shots seed))) := by
  have firstFP (i : Nat) (h : 0 < CpuMultiTarget.binWeight round weight first i state) : FirstProjectionTrace f (measuredPlane wide widen narrow) wide state first i
      read unit weight mul64 narrow32 square plus := by
    obtain ⟨finite,root,range,capacity,mass,guard,regular,tiny,rows,lanes,decode⟩ := firstRows i h
    exact ⟨finite,root,range,capacity,mass,guard,regular,tiny,rows,lanes,decode⟩
  have replayPrimitives (p : Word) (h : ∃ v, f.decode p = some v ∧ 0 < v) : SingleBinPrimitives f p := by
    obtain ⟨zz,zp,pz,subzz,subpp,magCheck,revMagCheck,zzLt,zpLt⟩ := primitives p h
    exact ⟨zero,h,zz,zp,pz,subzz,subpp,magCheck,revMagCheck,zzLt,zpLt⟩
  refine accepted_cpu_batch_from_decoded_projection wide widen narrow base f scratch err round roundProduct
    weight unit read mul64 narrow32 square plus prepare initial state first replay dest again limbs shots seed
    ⟨add,nonnegative,zeroWeight,unitPositive,same,support,words,allocate,gated,selectFirst,firstFP,width,room,
      zero,replayPrimitives,replayBins,writer,publish⟩ ?_
  intro i h
  obtain ⟨readRow,last,steps,finishRound,trace,finishError,margin⟩ := replayMargin i h
  exact ⟨readRow,last,steps,finishRound,trace,finishError,margin⟩

-- Record and enforce the kernel's actual axiom names, independent of
-- formatting or line wrapping in #print axioms.
run_cmd do
  let names ← Lean.collectAxioms ``CpuCollapseSurvivor.accepted_cpu_batch_from_decoded_projection
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  let extra := names.filter (fun ax => !allowed.contains ax)
  if !extra.isEmpty then
    Lean.throwError m!"unexpected axiom in CPU remeasurement public-count theorem: {extra.toList}"
  Lean.logInfo "CPU remeasurement public-count theorem: axiom allowlist checked"
