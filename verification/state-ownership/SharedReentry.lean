namespace SharedReentry

variable {C H E : Type} {n : Nat}

structure Resident (C H : Type) where
  client : C
  re : H
  im : H

structure Port (C H E : Type) (n : Nat) where
  sync : C → Except E Unit
  read : C → H → Except E (Fin n → Rat)

inductive Output (C H : Type) (n : Nat) where
  | held (owner : Resident C H)
  | host (state : Reusable.State n)

def interleave (re im : Fin n → Rat) : Reusable.State n :=
  fun i =>
    let j : Fin n := ⟨i.val / 2, by omega⟩
    if i.val % 2 = 0 then re j else im j

theorem components (a b : Fin n → Rat) (i : Fin n) :
    interleave a b ⟨2*i.val, by omega⟩ = a i ∧
    interleave a b ⟨2*i.val + 1, by omega⟩ = b i := by
  simp only [interleave]
  constructor
  · rw [ite_eq_left (by omega)]
    congr 1
    exact Fin.ext (by simp)
  · rw [ite_eq_right (by omega)]
    congr 1
    apply Fin.ext
    dsimp
    omega

def publish (p : Port C H E n) (client : C) (re im : H) (transfer : Bool) :
    Except E (Output C H n) :=
  let owner : Resident C H := ⟨client, re, im⟩
  (p.sync owner.client).bind fun _ =>
  if transfer then
    (p.read owner.client owner.re).bind fun r =>
    (p.read owner.client owner.im).bind fun i =>
    .ok (.host (interleave r i))
  else
    .ok (.held owner)

variable (p : Port C H E n) (client : C) (re im : H)

theorem retained (ok : p.sync client = .ok ()) :
    publish p client re im sourcePrepare = .ok (.held ⟨client, re, im⟩) := by
  simp [publish, sourcePrepare, ok, Except.bind]

theorem read_pair (x : Reusable.State n) :
    publish p client re im sourceRun = .ok (.host x) ↔
      p.sync client = .ok () ∧ ∃ a b, p.read client re = .ok a ∧ p.read client im = .ok b ∧
        x = interleave a b := by
  cases hs : p.sync client <;> cases hr : p.read client re <;> cases hi : p.read client im <;>
    simp [publish, sourceRun, hs, hr, hi, Except.bind, eq_comm]

theorem failed_read (e : E)
    (failure : p.sync client = .error e ∨
      (p.sync client = .ok () ∧ (p.read client re = .error e ∨
        (∃ a, p.read client re = .ok a ∧ p.read client im = .error e)))) :
    publish p client re im sourceRun = .error e := by
  rcases failure with bad | ⟨ok, bad | ⟨a, good, bad⟩⟩ <;>
    simp_all [publish, sourceRun, Except.bind]

def dispose (release : Resident C H → Except E Unit) (current : Option (Resident C H)) :
    Option (Resident C H) × Except E Unit :=
  (none, match current with | none => .ok () | some owner => release owner)

theorem release_once (release : Resident C H → Except E Unit) (owner : Resident C H) :
    (dispose release (some owner)).2 = release owner ∧
    dispose release (dispose release (some owner)).1 = (none, .ok ()) := ⟨rfl, rfl⟩

inductive Route where
  | cuda64 | vulkan32 | vulkan64

def Route.limit : Route → Rat
  | .vulkan32 => Reusable.sourceLimit32
  | _ => Reusable.sourceLimit64

def Route.delta : Route → Rat
  | .vulkan32 => Rat.divInt 1 100000
  | _ => Rat.divInt 1 1000000000000

theorem reentry_bound (ok : Reusable.State n → Bool)
    (repair : Reusable.State n → Option (Reusable.State n)) (u : Reusable.Upper)
    (d : Route) (y : Reusable.State n)
    (accepted : (publish p client re im sourceRun).toOption.bind
      (fun out => match out with
      | .host x => Reusable.checked ok repair u d.limit x
      | .held _ => none) = some y) :
    Reusable.checked ok repair u d.limit y = some y ∧
    ∃ a b, p.read client re = .ok a ∧ p.read client im = .ok b ∧
      (ok (interleave a b) = true → interleave a b = y) ∧
      ((Reusable.coords (interleave a b) y).map Reusable.exactChange).sum ≤ d.delta * d.delta := by
  have lo : 0 ≤ d.delta := by cases d <;> decide
  have hi : d.limit ≤ d.delta * d.delta := by
    cases d <;> unfold Route.limit Route.delta <;> rw [Rat.divInt_mul_divInt] <;> decide
  cases hs : publish p client re im sourceRun with
  | error => simp [hs, Except.toOption] at accepted
  | ok out =>
    cases out with
    | held => simp [hs, Except.toOption] at accepted
    | host x =>
      simp [hs, Except.toOption] at accepted
      obtain ⟨_, a, b, r, i, rfl⟩ := (read_pair p client re im x).mp hs
      obtain ⟨_, fixed, same, bound⟩ := Reusable.accepted_fixed ok repair u d.limit d.delta _ _ lo hi accepted
      exact ⟨fixed, a, b, r, i, same, bound⟩

#print axioms components
#print axioms retained
#print axioms read_pair
#print axioms failed_read
#print axioms release_once
#print axioms reentry_bound

end SharedReentry
