import Lean.Elab.Command
import Lean.Util.CollectAxioms
import TerminalPayload
import ActualDensityPayload

namespace DensityPayload

/-- Conservative exact-arithmetic lift of the checked Python sink. None cells
    represent nonfinite lanes. Shape evidence concerns ndarray/rank/dtype;
    the accepted native width is checked independently on the listed cells. -/
structure Diagonal where
  vectorShape : Bool
  cells : List (Option Rat)

structure Frame where
  diagonal : Option Diagonal
  trace : Rat

inductive Failure (E : Type) where
  | native (why : E)
  | absent | shape | nonfinite | negative | mass

inductive Public where
  | standard (counts : List (Nat × Nat))
  | ideal (weights : List (Nat × Rat))

inductive Factory where
  | circuit | idealCircuit | state | idealState

def selected (factory : Factory) : Bool × Bool :=
  let index := match factory with
    | .circuit => 0
    | .idealCircuit => 1
    | .state => 2
    | .idealState => 3
  ActualDensityPayload.modes[index]?.getD (false, false)

def publicRole : Factory → Bool × Bool
  | .circuit => (false,false)
  | .idealCircuit => (false,true)
  | .state => (true,false)
  | .idealState => (true,true)

-- Hold the projected factory names to their independently listed roles.
theorem selected_public_role (factory : Factory) : selected factory = publicRole factory := by
  cases factory <;> rfl

/-- Shape and every cell are checked before normalization. `massAdmitted`
    stands for the reached finite-sum/precision guard, not a new tolerance. -/
def validate {E : Type} (width : Nat) (massAdmitted : Rat → Bool)
    (raw : Diagonal) : Except (Failure E) (List Rat) :=
  if !raw.vectorShape || raw.cells.length != 2^width then .error .shape
  else
    match raw.cells.mapM id with
    | none => .error .nonfinite
    | some cells =>
      if cells.any (fun value => decide (value < 0)) then .error .negative
      else if !massAdmitted cells.sum then .error .mass
      else .ok (ActualDensityPayload.returned (TerminalPayload.normalize cells cells.sum))

-- The public factory has already accepted a positive shot count.
def serve {E : Type} (factory : Factory) (width shots : Nat) (massAdmitted : Rat → Bool)
    (native : Bool → Except E Frame) (draw : List Rat → Nat → List Nat) :
    Except (Failure E) Public :=
  match native (selected factory).1 with
  | .error err => .error (.native err)
  | .ok frame =>
    match frame.diagonal with
    | none => .error .absent
    | some diagonal =>
      match validate width massAdmitted diagonal with
      | .error fault => .error fault
      | .ok probabilities =>
        if (selected factory).2 then
          .ok (.ideal ((TerminalPayload.sparseRows 0 probabilities).map
            (fun row => (row.1, row.2 * (shots : Rat)))))
        else .ok (.standard (TerminalPayload.sparseRows 0 (draw probabilities shots)))

-- Reviewed norm representation assumption: positive finite summed mass and
-- exact supported add/divide lifts. The expected vector is defined on the
-- entered cells, not by reapplying their source-selected apparent order.
theorem ordered_terminal_vector (values : List Rat) :
    ActualDensityPayload.returned values = values := rfl

theorem accepts_same_vector {E : Type} (width : Nat) (massAdmitted : Rat → Bool)
    (raw : Diagonal) (values : List Rat)
    (shape : raw.vectorShape = true) (length : raw.cells.length = 2^width)
    (finite : raw.cells.mapM id = some values)
    (negative : values.any (fun value => decide (value < 0)) = false)
    (admitted : massAdmitted values.sum = true) :
    (validate width massAdmitted raw : Except (Failure E) (List Rat)) =
      .ok (TerminalPayload.normalize values values.sum) := by
  simp [validate, shape, length, finite, negative, admitted, ordered_terminal_vector]

/-- A successful NumPy draw supplies a dense count per input position, and
    its Nat counts sum to shots; no finite frequency or last-cell law asserted.
    Each invocation conditions on its own reached frame for the source route. -/
theorem public_from_entered_diagonal {E : Type} (factory : Factory) (width shots : Nat)
    (massAdmitted : Rat → Bool) (native : Bool → Except E Frame)
    (draw : List Rat → Nat → List Nat) (frame : Frame) (raw : Diagonal) (values : List Rat)
    (reached : native (publicRole factory).1 = .ok frame) (diagonal : frame.diagonal = some raw)
    (shape : raw.vectorShape = true) (length : raw.cells.length = 2^width)
    (finite : raw.cells.mapM id = some values)
    (negative : values.any (fun value => decide (value < 0)) = false)
    (admitted : massAdmitted values.sum = true) :
    let probabilities := TerminalPayload.normalize values values.sum
    serve factory width shots massAdmitted native draw =
      if (publicRole factory).2 then
        .ok (.ideal ((TerminalPayload.sparseRows 0 probabilities).map
          (fun row => (row.1, row.2 * (shots : Rat)))))
      else .ok (.standard (TerminalPayload.sparseRows 0 (draw probabilities shots))) := by
  simp [serve, selected_public_role, reached, diagonal,
    accepts_same_vector width massAdmitted raw values shape length finite negative admitted]

theorem validation_first_failure {E : Type} (width : Nat) (massAdmitted : Rat → Bool)
    (raw : Diagonal) (values : List Rat) :
    (raw.vectorShape = false ∨ raw.cells.length ≠ 2^width →
      (validate width massAdmitted raw : Except (Failure E) (List Rat)) = .error .shape) ∧
    (raw.vectorShape = true → raw.cells.length = 2^width → raw.cells.mapM id = none →
      validate width massAdmitted raw = .error (.nonfinite : Failure E)) ∧
    (raw.vectorShape = true → raw.cells.length = 2^width → raw.cells.mapM id = some values →
      values.any (fun value => decide (value < 0)) = true →
      validate width massAdmitted raw = .error (.negative : Failure E)) ∧
    (raw.vectorShape = true → raw.cells.length = 2^width → raw.cells.mapM id = some values →
      values.any (fun value => decide (value < 0)) = false → massAdmitted values.sum = false →
      validate width massAdmitted raw = .error (.mass : Failure E)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro bad
    rcases bad with bad | bad <;> simp [validate, bad]
  · intro shape length bad
    simp [validate, shape, length, bad]
  · intro shape length cells bad
    simp [validate, shape, length, cells, bad]
  · intro shape length cells nonnegative bad
    simp [validate, shape, length, cells, nonnegative, bad]

theorem first_failure {E : Type} (factory : Factory) (width shots : Nat)
    (massAdmitted : Rat → Bool) (native : Bool → Except E Frame) (draw : List Rat → Nat → List Nat)
    (frame : Frame) (raw : Diagonal) (err : E) (fault : Failure E) :
    (native (selected factory).1 = .error err →
      serve factory width shots massAdmitted native draw = .error (.native err)) ∧
    (native (selected factory).1 = .ok frame → frame.diagonal = none →
      serve factory width shots massAdmitted native draw = .error .absent) ∧
    (native (selected factory).1 = .ok frame → frame.diagonal = some raw →
      validate width massAdmitted raw = .error fault →
      serve factory width shots massAdmitted native draw = .error fault) := by
  refine ⟨?_, ?_, ?_⟩
  · intro fail
    simp [serve, fail]
  · intro reached absent
    simp [serve, reached, absent]
  · intro reached diagonal rejected
    simp [serve, reached, diagonal, rejected]

-- Demand the real selected basis of every accepted bin, not merely its size
-- or total; a reversed source vector cannot pass this checked type.
example (width : Nat) (massAdmitted : Rat → Bool) (raw : Diagonal) (values : List Rat)
    (shape : raw.vectorShape = true) (length : raw.cells.length = 2^width)
    (finite : raw.cells.mapM id = some values)
    (negative : values.any (fun value => decide (value < 0)) = false)
    (admitted : massAdmitted values.sum = true) (basis : Nat) :
    ∃ q, (validate width massAdmitted raw : Except (Failure Unit) (List Rat)) = .ok q ∧
      q[basis]? = values[basis]?.map (· / values.sum) := by
  refine ⟨_, accepts_same_vector _ _ _ _ shape length finite negative admitted, ?_⟩
  simp [TerminalPayload.normalize, List.getElem?_map]

-- Ordinary consumer: demand both public branches on the same entered
-- coordinates, rather than trusting a theorem name or matching totals alone.
theorem public_rows {E : Type} (factory : Factory) (width shots : Nat) (positive : 0 < shots)
    (massAdmitted : Rat → Bool) (native : Bool → Except E Frame)
    (draw : List Rat → Nat → List Nat) (frame : Frame) (raw : Diagonal) (values : List Rat)
    (reached : native (publicRole factory).1 = .ok frame) (diagonal : frame.diagonal = some raw)
    (shape : raw.vectorShape = true) (length : raw.cells.length = 2^width)
    (finite : raw.cells.mapM id = some values)
    (negative : values.any (fun value => decide (value < 0)) = false)
    (admitted : massAdmitted values.sum = true) (positiveSum : 0 < values.sum)
    (countShape : (publicRole factory).2 = false → (draw (TerminalPayload.normalize values values.sum) shots).length = values.length)
    (countMass : (publicRole factory).2 = false → (draw (TerminalPayload.normalize values values.sum) shots).sum = shots) :
    let q := TerminalPayload.normalize values values.sum
    q.sum = 1 ∧
    (if (publicRole factory).2 then
      ∃ rows, serve factory width shots massAdmitted native draw = .ok (.ideal rows) ∧
        ∀ key weight, (key, weight) ∈ rows ↔
          ∃ mass, values[key]? = some mass ∧ (mass / values.sum) * (shots : Rat) = weight ∧ 0 < weight
    else
      ∃ rows, serve factory width shots massAdmitted native draw = .ok (.standard rows) ∧
        (rows.map Prod.snd).sum = shots ∧
        ∀ key count, (key,count) ∈ rows ↔
          key < values.length ∧ (draw q shots)[key]? = some count ∧ 0 < count) := by
  refine ⟨TerminalPayload.normalize_unit _ _ rfl positiveSum, ?_⟩
  let q := TerminalPayload.normalize values values.sum
  have endpoint := public_from_entered_diagonal factory width shots massAdmitted native draw frame
    raw values reached diagonal shape length finite negative admitted
  dsimp only at endpoint
  by_cases ideal : (publicRole factory).2 = true
  · rw [ite_eq_left ideal]
    obtain ⟨rows, encoded, _, basis⟩ := TerminalPayload.ideal_public values values.sum shots positive
    have e : (TerminalPayload.sparseRows 0 q).map
        (fun row => (row.1, row.2 * (shots : Rat))) = rows := by
      simpa [q, TerminalPayload.ideal, Except.map] using encoded
    dsimp only [q] at e
    rw [ite_eq_left ideal, e] at endpoint
    exact ⟨rows, endpoint, basis⟩
  · rw [ite_eq_right ideal]
    have qLength : q.length = values.length := by simp [q, TerminalPayload.normalize]
    have standard : (publicRole factory).2 = false := Bool.eq_false_iff.mpr ideal
    obtain ⟨rows, encoded, _, mass, basis⟩ := TerminalPayload.standard_public q
      (fun probabilities => draw probabilities shots) shots ((countShape standard).trans qLength.symm) (countMass standard)
    have e : TerminalPayload.sparseRows 0 (draw q shots) = rows := by
      simpa [TerminalPayload.standard, Except.map] using encoded
    dsimp only [q] at e
    rw [ite_eq_right ideal, e] at endpoint
    exact ⟨rows, endpoint, mass, by simpa [qLength] using basis⟩

-- Competing later outcomes do not change the first typed public failure;
-- demand each validator refusal in the same source-selected native call.
example {E : Type} (factory : Factory) (width shots : Nat) (massAdmitted : Rat → Bool)
    (native : Bool → Except E Frame) (draw : List Rat → Nat → List Nat)
    (frame : Frame) (raw : Diagonal) (values : List Rat) (earliest : E) :
    let chosen := native (selected factory).1
    let emit := serve factory width shots massAdmitted native draw
    let reached := chosen = .ok frame ∧ frame.diagonal = some raw
    let shaped := raw.vectorShape = true ∧ raw.cells.length = 2^width
    let finite := raw.cells.mapM id = some values
    let hasNegative := values.any (fun value => decide (value < 0))
    (chosen = .error earliest → emit = .error (.native earliest)) ∧
    (chosen = .ok frame → frame.diagonal = none → emit = .error .absent) ∧
    (reached → (raw.vectorShape = false ∨ raw.cells.length ≠ 2^width) → emit = .error .shape) ∧
    (reached → shaped → raw.cells.mapM id = none → emit = .error .nonfinite) ∧
    (reached → shaped → finite → hasNegative = true → emit = .error .negative) ∧
    (reached → shaped → finite → hasNegative = false → massAdmitted values.sum = false →
      emit = .error .mass) := by
  dsimp only
  let stop fault :=
    (first_failure factory width shots massAdmitted native draw frame raw earliest fault).2.2
  let invalid := validation_first_failure (E := E) width massAdmitted raw values
  refine ⟨(first_failure factory width shots massAdmitted native draw frame raw earliest .shape).1,
    (first_failure factory width shots massAdmitted native draw frame raw earliest .shape).2.1,
    ?_, ?_, ?_, ?_⟩
  · rintro ⟨reached, diagonal⟩ shape
    exact stop .shape reached diagonal (invalid.1 shape)
  · rintro ⟨reached, diagonal⟩ ⟨shape, widthOK⟩ nonfinite
    exact stop .nonfinite reached diagonal (invalid.2.1 shape widthOK nonfinite)
  · rintro ⟨reached, diagonal⟩ ⟨shape, widthOK⟩ finite negative
    exact stop .negative reached diagonal (invalid.2.2.1 shape widthOK finite negative)
  · rintro ⟨reached, diagonal⟩ ⟨shape, widthOK⟩ finite nonnegative mass
    exact stop .mass reached diagonal (invalid.2.2.2 shape widthOK finite nonnegative mass)

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``ordered_terminal_vector, ``accepts_same_vector, ``selected_public_role,
      ``public_from_entered_diagonal, ``validation_first_failure, ``first_failure] do
    let forbidden := (← Lean.collectAxioms name).filter (fun axiomName => !allowed.contains axiomName)
    if !forbidden.isEmpty then
      Lean.throwError m!"{name}: unexpected axioms {forbidden.toList}"

end DensityPayload
