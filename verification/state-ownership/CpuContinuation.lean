namespace CpuContinuation
open CpuMixedSchedule CpuMixedSource CpuReturnReentry

variable {n : Nat}

inductive Gate (n : Nat) where
  | cx (c t : Fin n) (ne : t.val ≠ c.val)
  | exchange (a b : Fin n) (ne : a.val ≠ b.val)

-- Source roles

def dest : Gate n → Basis n ≃ Basis n
  | .cx c t h => cnot c t h
  | .exchange a b h => swap a b h

def plane (v : Basis n → A) : Gate n → Basis n → A
  | .cx c t _ => (List.finRange (2^n)).foldl
      (pairStore (cnotPeer t) (fun i => NativeScalarCpu.cnotOwner c.val t.val i.val)) v
  | .exchange a b _ => (List.finRange (2^n)).foldl
      (pairStore (swapPeer a b) (fun i => NativeScalarCpu.swapOwner a.val b.val i.val)) v

def step (_p : Precision) (v : Basis n → A × A) (g : Gate n) (i : Basis n) :=
  (plane (fun j => (v j).1) g i, plane (fun j => (v j).2) g i)

theorem forward (p : Precision) (gs : List (Gate n)) (v : Basis n → A × A) (i : Basis n) :
    gs.foldl (step p) v (gs.foldl (fun j g => dest g j) i) = v i := by
  induction gs generalizing v i with
  | nil => rfl
  | cons g gs ih =>
    rw [List.foldl_cons, List.foldl_cons, ih]
    unfold step
    cases g with
    | cx c t h =>
      simp only [plane, dest, native_cnot c t h]
      rw [show ∀ x, cnot c t h (cnot c t h x) = x from (cnot c t h).symm_apply_apply]
    | exchange a b h =>
      simp only [plane, dest, native_swap a b h]
      rw [show ∀ x, swap a b h (swap a b h x) = x from (swap a b h).symm_apply_apply]

abbrev Memory (n : Nat) := Basis n → Amp

def planes (s : Memory n) :=
  (List.ofFn fun i => (s i).1, List.ofFn fun i => (s i).2)

def width : Precision → Nat
  | .f32 => 8
  | .f64 => 16

abbrev Rows := List Amp

def widenRows (p : Precision) (v : Rows) :=
  v.map fun z => (widen p z.1, widen p z.2)

def copy (p : Precision) (v : Memory n) (i : Basis n) : Amp :=
  (narrowImage p (widen p (v i).1), narrowImage p (widen p (v i).2))

open Reusable

-- Validation and the finite-mass/scale/cast/allocation primitives are external.
-- A failure of those primitives retains its own error. The repair budget uses
-- the post-cast components in the actual interleaved order.
structure Check (F : Type) where
  accepted : Rows → Bool
  scale : Rows → Option (Fields → Fields)
  reserve : Nat → Except F Unit
  cuda : Bool
  cudaNorm : List Fields → Bool
  value : Fields → Rat
  decode : Nat → Rat
  round : Rat → Nat
  refused : F

-- A scale supplies only the rounded scalar operation. The allocation and
-- each real/imaginary write are selected by Qulomb.
def Check.rescale (c : Check F) (v : Rows) : Except F Rows :=
  match c.scale v with
  | none => .error c.refused
  | some component =>
    (c.reserve v.length).map fun _ => v.map fun z => (component z.1, component z.2)

theorem repair_length (c : Check F) (x y : Rows) (ok : c.rescale x = .ok y) :
    y.length = x.length := by
  cases hs : c.scale x <;> cases hr : c.reserve x.length <;>
    simp [Check.rescale, hs, hr, Except.map] at ok
  rw [← ok, List.length_map]

def deviceCheck (p : Precision) (c : Check F) (v : Rows) :=
  if c.cuda then match p with
    | .f32 => c.cudaNorm (sourcePlanes v)
    | .f64 => false
  else true

def changes (c : Check F) (v y : Rows) :=
  (v.zip y).flatMap fun (x,z) => [(c.value x.1,c.value z.1),(c.value x.2,c.value z.2)]

def limit : Precision → Rat
  | .f32 => sourceLimit32
  | .f64 => sourceLimit64

def delta : Precision → Rat
  | .f32 => Rat.divInt 1 100000
  | .f64 => Rat.divInt 1 1000000000000

def checkedReturn (p : Precision) (c : Check F) (v : Rows) : Except F Rows :=
  if c.accepted v then .ok v else
  (c.rescale v).bind fun y =>
    match (changes c v y).foldlM (roundedStep c.decode c.round) 0 with
    | some cost => if cost ≤ limit p && (c.accepted y && deviceCheck p c y) then .ok y else .error c.refused
    | none => .error c.refused

theorem rejected_raw (p : Precision) (c : Check F) (v : Rows) (bad : c.accepted v = false) :
    checkedReturn p c v = match c.rescale v with
      | .error e => .error e
      | .ok y => match (changes c v y).foldlM (roundedStep c.decode c.round) 0 with
        | none => .error c.refused
        | some cost =>
          if cost ≤ limit p ∧ c.accepted y = true ∧ deviceCheck p c y = true then .ok y else .error c.refused := by
  cases h : c.rescale v with
  | error => simp [checkedReturn, bad, h, Except.bind]
  | ok y =>
    cases hd : (changes c v y).foldlM (roundedStep c.decode c.round) 0 <;>
      simp [checkedReturn, bad, h, hd, Except.bind]

theorem returned (p : Precision) (c : Check F) (v y : Rows)
    (order : orderedFinite c.decode)
    (nearest : ∀ q, c.round q < sourceInfinity64 → nearestCode c.decode q (c.round q))
    (success : checkedReturn p c v = .ok y) :
    c.accepted y = true ∧ checkedReturn p c y = .ok y ∧
      ((c.accepted v = true ∧ y = v) ∨ (c.accepted v = false ∧ y.length = v.length ∧
        ((changes c v y).map exactChange).sum ≤ delta p * delta p)) := by
  unfold checkedReturn at success
  split at success
  · rename_i ok
    cases success
    exact ⟨ok, by simp [checkedReturn, ok], .inl ⟨ok,rfl⟩⟩
  · rename_i bad
    cases h : c.rescale v with
    | error e => simp [h, Except.bind] at success
    | ok z =>
      simp only [h, Except.bind] at success
      split at success
      · rename_i cost folded
        split at success
        · rename_i guard
          cases success
          simp only [Bool.and_eq_true, decide_eq_true_eq] at guard
          refine ⟨guard.2.1, by simp [checkedReturn, guard.2.1], .inr
            ⟨by simpa using bad, repair_length _ _ _ h, ?_⟩⟩
          apply source_budget_sound _ _ order nearest _ cost (limit p) _ folded guard.1
          cases p
          · have h := source_threshold_f32; rw [Rat.pow_succ, Rat.pow_one] at h; exact h
          · have h := source_threshold_f64; rw [Rat.pow_succ, Rat.pow_one] at h; exact h
        · contradiction
      · contradiction

def finish (p : Precision) (c : Check F) (raw : Except F Rows) : Except F Rows :=
  raw.bind fun v => (checkedReturn p c v).map (widenRows p)

end CpuContinuation
