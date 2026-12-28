namespace QuriVM

inductive Factory where
  | vectorSample | stochastic | vectorEstimate | density

-- Objects are opaque identities, including a state with initial amplitudes.
inductive Job (A : Type) where
  | sample (circuit : A) (shots : Int)
  | estimate (operator state : A)

structure Call (A : Type) where
  factory : Factory
  device : String
  precision : A
  noise : Option A
  job : Job A
  managed : Bool

variable {A E R : Type}

def requested (d : String) (p : A) (n : Option A) (j : Job A) : Call A :=
  match j, n with
  | .sample .., none => ⟨.vectorSample,d,p,n,j,false⟩
  | .sample .., some _ => ⟨.stochastic,d,p,n,j,false⟩
  | .estimate .., none => ⟨.vectorEstimate,d,p,n,j,true⟩
  | .estimate .., some _ => ⟨.density,d,p,n,j,false⟩

-- EXTRACTED

theorem routes (d : String) (p : A) (n : Option A) (j : Job A) :
    source d p n j = requested d p n j := by
  cases j <;> cases n <;> rfl

-- The outer error is a failed factory or context entry. The inner result
-- is the callback's reply. Record exit attempts even if cleanup fails.
def finish (managed : Bool) (reply : Except E (Except E R)) (exit : Except E Unit) :
    Bool × Except E R :=
  match reply with
  | .error e => (false, .error e)
  | .ok answer =>
    if managed then
      (true, match answer with
             | .error e => .error e
             | .ok v => exit.map (fun _ => v))
    else (false, answer)

def run (lower : Call A → Except E (Except E R)) (exit : Except E Unit)
    (d : String) (p : A) (n : Option A) (j : Job A) :=
  let c := source d p n j
  finish c.managed (lower c) exit

theorem before_entry (lower : Call A → Except E (Except E R)) (exit : Except E Unit)
    (d : String) (p : A) (n : Option A) (j : Job A) (e : E)
    (failed : lower (requested d p n j) = .error e) :
    run lower exit d p n j = (false, .error e) := by
  unfold run
  rw [routes]
  simp [failed, finish]

theorem entered (lower : Call A → Except E (Except E R)) (exit : Except E Unit)
    (d : String) (p : A) (n : Option A) (j : Job A) (answer : Except E R)
    (called : lower (requested d p n j) = .ok answer) :
    run lower exit d p n j =
      match j, n with
      | .estimate .., none => (true, match answer, exit with
        | .ok _, .error e => .error e
        | a, _ => a)
      | _, _ => (false, answer) := by
  unfold run
  rw [routes]
  simp only [called]
  cases j <;> cases n <;> cases answer <;> cases exit <;> rfl

end QuriVM
