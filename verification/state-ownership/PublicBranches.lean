namespace AcceptedBranches
open CpuReturnReentry CpuContinuation
abbrev Word (p : Precision) := {w : Fields // supported p w}
abbrev Vector (p : Precision) := List (Word p × Word p)
def castPair (f : A → B) (z : A × A) := (f z.1, f z.2)
def erase (v : Vector p) : Rows := v.map (castPair Subtype.val)

theorem copied (p : Precision) (v : Vector p) :
    (widenRows p (erase v)).map (castPair (narrowImage p)) = erase v := by
  simp only [erase, widenRows, List.map_map, Function.comp_def, castPair]
  apply List.map_congr_left
  intro z _
  simp [castPair, cast_roundtrip p _ z.1.property, cast_roundtrip p _ z.2.property]

def prec : Precision → InitialStateHandoff.Precision
  | .f32 => .f32
  | .f64 => .f64

def number (p : Precision) (w : Fields) : Rat :=
  let m := match p with | .f32 => magnitude32 w | .f64 => magnitude64 w
  let q := (m : Rat) / 2^1074
  if w.negative then -q else q

def decodeRow (p : Precision) (z : Amp) : Option InitialStateHandoff.Amp :=
  let valid := fun w : Fields => match p with
    | .f32 => decide (w.exponent < 255 ∧ w.fraction < 2^23)
    | .f64 => decide (w.exponent < 2047 ∧ w.fraction < 2^52)
  if valid z.1 && valid z.2 then some (number p z.1,number p z.2) else none

abbrev Outcome := InitialStateHandoff.Outcome
def validate (rn : Rat → Rat) (p : Precision) (n : Nat) (v : Rows) :=
  InitialStateHandoff.validateInput rn (prec p) (2^n) (v.map (decodeRow p))

-- Instantiate at production, including the post-repair check.
def producer (rn : Rat → Rat) (bits n : Nat) (p : Precision) (c : Check E) : Check E :=
  { c with accepted := fun v => decide (n < bits ∧ validate rn p n v = .accepted),
           value := number p }

theorem accepted (c : Check E) (p : Precision) (x y : Rows)
    (h : checkedReturn p c x = .ok y) : c.accepted y = true := by
  unfold checkedReturn at h
  split at h
  · cases h; assumption
  · cases hr : c.rescale x with
    | error => simp [hr, Except.bind] at h
    | ok z =>
      simp only [hr, Except.bind] at h
      split at h
      · split at h
        · rename_i guard
          cases h
          simp only [Bool.and_eq_true] at guard
          exact guard.2.1
        · contradiction
      · contradiction

abbrev Planes := List Fields × List Fields
-- Rust split loop
theorem split_exact (v : Rows) (s : Planes) :
    v.foldl push s = (s.1 ++ v.map Prod.fst, s.2 ++ v.map Prod.snd) := by
  induction v generalizing s with
  | nil => simp
  | cons z zs ih => simp [ih, push]

inductive Failure (E : Type) where
  | original (e : E)
  | qubitCountTooLarge (n : Nat)
  | invalidInput (why : Outcome)
  | unsupportedPrecision
  | sizeOverflow (p : InitialStateHandoff.Precision)
  | allocation (bytes : Nat) (message : String)

structure Ports (E : Type) where
  conversion : Except E Nat
  backend : Except E Unit
  copy : Except E Unit
  reserve : Bool → Nat → Except String Unit

def allocate (r : Ports E) (p : InitialStateHandoff.Precision) (bits len : Nat) :
    Except (Failure E) Unit :=
  let bytes := len * (match p with | .f32 => 4 | .f64 => 8)
  if bytes < 2^bits then
    ((r.reserve false len).mapError (.allocation bytes)).bind fun _ =>
      (r.reserve true len).mapError (.allocation bytes)
  else .error (.sizeOverflow p)

def request (rn : Rat → Rat) (r : Ports E) (bits m : Nat) (p : Precision)
    (requested : InitialStateHandoff.Precision) (v : Rows) : Except (Failure E) Planes :=
  if m < bits then
    let result := validate rn p m v
    if result = .accepted then
      if prec p = requested then
        (allocate r (prec p) bits v.length).map fun _ => v.foldl push ([],[])
      else .error .unsupportedPrecision
    else .error (.invalidInput result)
  else .error (.qubitCountTooLarge m)

def prepare (rn : Rat → Rat) (r : Ports E) (bits : Nat) (p : Precision)
    (previous : Rows) : Except (Failure E) Planes :=
  (r.conversion.mapError Failure.original).bind fun m =>
  (r.backend.mapError Failure.original).bind fun _ =>
  (r.copy.mapError Failure.original).bind fun _ =>
  request rn r bits m p (prec p) (previous.map (castPair (narrowImage p)))

def branches (r : Ports E) (bits n : Nat) (p : Precision)
    (v : Vector p) : Except (AcceptedBranches.Failure E) AcceptedBranches.Planes :=
      match r.conversion with
      | .error e => .error (.original e)
      | .ok m => match r.backend with
        | .error e => .error (.original e)
        | .ok _ => match r.copy with
          | .error e => .error (.original e)
          | .ok _ =>
            if m = n then
              (allocate r (prec p) bits (2^n)).map fun _ =>
                ((erase v).map Prod.fst, (erase v).map Prod.snd)
            else if m < bits then .error (.invalidInput .shape)
            else .error (.qubitCountTooLarge m)

theorem reentry (rn : Rat → Rat) (r : Ports E) (bits n : Nat) (p : Precision)
    (c : Check E) (raw : Rows) (v : Vector p) (previous : Rows)
    (checked : checkedReturn p (producer rn bits n p c) raw = .ok (erase v))
    (argument : previous = widenRows p (erase v)) :
    prepare rn r bits p previous =
      branches r bits n p v := by
  unfold branches
  have ok := accepted _ _ _ _ checked
  simp only [producer, decide_eq_true_eq] at ok
  obtain ⟨bound, valid⟩ := ok
  have len : (erase v).length = 2^n := by
    apply Classical.byContradiction
    intro bad
    simp [validate, InitialStateHandoff.validateInput, bad] at valid
  subst previous
  unfold prepare
  rw [copied]
  cases hc : r.conversion with
  | error => rfl
  | ok m =>
    cases hb : r.backend with
    | error => rfl
    | ok u =>
      cases ha : r.copy with
      | error => rfl
      | ok t =>
        simp only [Except.mapError, Except.bind]
        by_cases same : m = n
        · subst m
          simp [request, bound, valid, len, split_exact]
        · have ne : (2:Nat)^n ≠ 2^m := by
            intro eq
            rcases Nat.lt_or_gt_of_ne same with lt | gt
            · have := Nat.pow_lt_pow_right (by decide : 1 < (2:Nat)) lt
              omega
            · have := Nat.pow_lt_pow_right (by decide : 1 < (2:Nat)) gt
              omega
          have shape : validate rn p m (erase v) = .shape := by
            simp [validate, InitialStateHandoff.validateInput, len, ne]
          simp [request, same, shape]
#print axioms reentry
end AcceptedBranches
