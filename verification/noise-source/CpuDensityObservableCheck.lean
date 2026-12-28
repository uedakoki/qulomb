import CpuDensityObservable
import Lean.Elab.Command
import Lean.Util.CollectAxioms

open CpuDensityObservable PythonWeighted
open PreparedCpuRoundoff (components products productsRadius sumRadius)
open scoped BigOperators

-- Use the independently indexed row and its separately rounded real products.
example (rnd : R → R) (rho : Matrix) (d i : Nat) (word : PauliReduction.Word) :
    machineRow rnd rho d word i =
      let (target, phase) := word.foldl (PauliReduction.advance i) (i, (1, 0))
      let index := i*d+target
      rnd (rnd (phase.1 * rho.re[index]?.getD 0) - rnd (phase.2 * rho.im[index]?.getD 0)) :=
  row_reads_committed_planes rnd rho d word i

example (trace : R) (leaf : PauliReduction.Word → R) (terms : Terms) :
    readSlots trace terms ((terms.filterMap Prod.fst).map leaf) =
      some (terms.map fun t => t.1.elim trace leaf) :=
  reads_requested trace leaf terms

example {E : Type} (rnd : R → R) (ver : Fin 3) (n : Nat) (ts : Terms)
    (start : Except E Matrix) (pre : List (Step E)) (live dst : Matrix)
    (apply : Matrix → Except E Matrix) (ideal : Nat → Nat → Pair) (δ : R)
    (before : execute start pre = .ok live) (copied : apply live = .ok dst)
    (cells : CellBound dst ideal (2^n) δ) (qs : ∀ w ∈ ts.filterMap Prod.fst, ∀ f ∈ w, f.2 < n)
    (traceOK : R → Except E Unit) (slotOK : List R → Except E Unit)
    (trace : traceOK (nativeTrace rnd dst (2^n)) = .ok ())
    (slots : slotOK ((ts.filterMap Prod.fst).map (nativePauli rnd dst (2^n))) = .ok ())
    (zero : rnd 0 = 0) (idem : ∀ x, rnd (rnd x) = rnd x) :
    let coeff := ts.map Prod.snd
    let scores := ts.map fun t => t.1.elim (nativeTrace rnd dst (2^n)) (nativePauli rnd dst (2^n))
    let ref := WeightedReduction.reference
      (ts.map fun t => (idealPauli ideal (2^n) (t.1.getD []), 0)) coeff
    ∃ out, observeRun rnd ver (2^n) ts start (pre ++ [.channel apply])
        traceOK (.ok ()) slotOK = .ok (some out) ∧
      ∀ imag,
        some (components imag out) = versionedLane ver.val rnd (products rnd imag coeff scores) ∧
        |components imag out - components imag ref| ≤
          productsRadius rnd imag coeff scores
            (ts.map fun t => t.1.elim (traceRadius rnd dst (2^n) δ)
              (fun w => pauliRadius rnd dst (2^n) w δ)) +
          sumRadius (SourceCPythonWeighted.nativeModes[ver.val]?.getD false) rnd
            (products rnd imag coeff scores) := by
  simpa only [observedScores, referenceScores, scoreRadii, List.map_map, Function.comp_def] using
    consumed_channel_result rnd ver n ts start pre live dst apply ideal δ before copied cells qs
      traceOK slotOK trace slots zero idem

example {E : Type} (rnd : R → R) (ver : Fin 3) (d : Nat) (ts : Terms)
    (live : Matrix) (apply : Matrix → Except E Matrix) (e : E) (rest : List (Step E))
    (tr : R → Except E Unit) (reserve : Except E Unit) (slots : List R → Except E Unit)
    (bad : apply live = .error e) :
    observeRun rnd ver d ts (.ok live) (.channel apply :: rest) tr reserve slots = .error e :=
  (run_first_failure rnd ver d ts live apply e rest tr reserve slots bad).2

-- The trace of the committed matrix is checked regardless of later outcomes.
example {E : Type} (rnd : R → R) (ver : Fin 3) (d : Nat) (ts : Terms)
    (start : Except E Matrix) (steps : List (Step E)) (dst : Matrix)
    (reached : execute start steps = .ok dst)
    (tr : R → Except E Unit) (reserve : Except E Unit) (slots : List R → Except E Unit)
    (traceErr : E) (bad : tr (nativeTrace rnd dst d) = .error traceErr) :
    observeRun rnd ver d ts start steps tr reserve slots = .error traceErr := by
  rw [observeRun, reached]
  exact (early_failure rnd ver d ts dst traceErr tr reserve slots bad).2

example {E : Type} (rnd : R → R) (ver : Fin 3) (d : Nat) (ts : Terms)
    (dst : Matrix) (e : E) (tr : R → Except E Unit) (slots : List R → Except E Unit)
    (ok : tr (nativeTrace rnd dst d) = .ok ())
    (bad : slots ((ts.filterMap Prod.fst).map (nativePauli rnd dst d)) = .error e) :
    publish rnd ver d ts (.ok dst) tr (.error e) slots = .error e ∧
    publish rnd ver d ts (.ok dst) tr (.ok ()) slots = .error e :=
  late_failure rnd ver d ts dst e tr slots ok bad

run_cmd do
  let allowed := [`propext, `Classical.choice, `Quot.sound]
  for theoremName in [`CpuDensityObservable.row_reads_committed_planes,
      `CpuDensityObservable.reads_requested, `CpuDensityObservable.consumed_channel_result,
      `CpuDensityObservable.run_first_failure, `CpuDensityObservable.early_failure,
      `CpuDensityObservable.late_failure] do
    let axioms ← Lean.collectAxioms theoremName
    for axiomName in axioms do
      unless allowed.contains axiomName do
        throwError "{theoremName}: unapproved axiom {axiomName}"
  Lean.logInfo "CPU density estimator endpoints: foundation axiom allowlist checked"
