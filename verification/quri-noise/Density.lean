import PublicNoise
import DensityGuard

namespace PublicNoise
open Schedule Kraus Lean.Grind
variable {G N S E I R : Type}

-- One iteration consumes one application or one gate. Neither loop advances the
-- gate cursor when processing another application at the current boundary.
def consume : Nat → Nat → List G → List (Nat × N) → List (G ⊕ N)
  | 0, _, _, _ => []
  | fuel+1, k, gs, apps =>
    match apps with
    | (j,n) :: rest =>
      if due j k then .inr n :: consume fuel k gs rest
      else match gs with
        | [] => []
        | g :: tail => .inl g :: consume fuel (k+1) tail apps
    | [] => match gs with
      | [] => []
      | g :: tail => .inl g :: consume fuel (k+1) tail []

private theorem restore (k : Nat) (t : List (G ⊕ N)) :
    let (gs, ns) := lower k t
    consume (gs.length + ns.length) k gs ns = t := by
  induction t generalizing k with
  | nil => rfl
  | cons x xs ih =>
    cases x with
    | inr n =>
      simp only [lower, List.length_cons, ← Nat.add_assoc, consume, due, ite_true]
      exact congrArg (List.cons (.inr n)) (ih k)
    | inl g =>
      have ge := lower_ge (k+1) xs
      specialize ih (k+1)
      cases h : (lower (k+1) xs).2 with
      | nil =>
        simp [lower, h, consume] at ih ⊢
        exact ih
      | cons p rest =>
        obtain ⟨j,n⟩ := p
        have ne : j ≠ k := Nat.ne_of_gt (ge (j,n) (by rw [h]; simp))
        simp only [lower, h, List.length_cons, Nat.succ_add, consume, due, ne, ite_false] at ih ⊢
        exact congrArg (List.cons (.inl g)) ih

theorem published_plane (p : Precision) (prior next : I) (len i : Nat) :
    commit p prior next = next ∧ offset len i = i * len + i := by
  cases p <;> exact ⟨rfl,rfl⟩

theorem channel_input (targets : List Nat) (len dim row col inner : Nat) :
    DensityCpuSource.targets targets = targets ∧
    NativeCpuTrace.leftCoefficient dim row inner = row * dim + inner ∧
    NativeCpuTrace.rightCoefficient dim col inner = col * dim + inner ∧
    NativeCpuTrace.sourceIndex len row col = row * len + col := by
  exact ⟨rfl,rfl,rfl,rfl⟩

def scheduled (tail : List N) (steps : List (GateStep G N)) :=
  let gs := native steps
  let apps := plan 0 tail steps
  consume (gs.length + apps.length) 0 gs apps

theorem consumes_plan (tail : List N) (steps : List (GateStep G N)) :
    scheduled tail steps = source tail steps := by
  have h := restore 0 (source tail steps)
  rw [placement] at h
  exact h

theorem consumed_observation [CommSemiring R] (basis : List I) (star : R → R)
    (z : star 0 = 0) (add : ∀ a b, star (a+b) = star a + star b)
    (mul : ∀ a b, star (a*b) = star a * star b)
    (gate : G → Mat I R) (channelAt : N → List (Mat I R))
    (tail : List N) (steps : List (GateStep G N))
    (states : List (I → R)) (observable : Mat I R) :
    let decode := Sum.elim (fun g => [gate g]) channelAt
    observe basis observable (((scheduled tail steps).map decode).foldl
      (fun rho ks => channel basis star ks rho) (mix star states)) =
    total (((source tail steps).map decode).foldl (fun xs ks => paths basis ks xs) states)
      (fun v => observe basis observable (outer star v)) :=
  ordered_observation basis star z add mul gate channelAt tail steps _ (by
    rw [consumes_plan, placement]) states observable

theorem first_refusal {A : Type} (tail : List N) (steps : List (GateStep G N))
    (perform : S → G ⊕ N → Except E S) (publish : S → Except E A)
    (initial before : S) (front pending : List (G ⊕ N)) (bad : G ⊕ N) (e : E)
    (splitAt : source tail steps = front ++ bad :: pending)
    (prior : front.foldlM perform initial = .ok before)
    (failed : perform before bad = .error e) :
    ((scheduled tail steps).foldlM perform initial).bind publish = .error e := by
  rw [consumes_plan, splitAt, List.foldlM_append, prior]
  change ((bad :: pending).foldlM perform before).bind publish = .error e
  rw [List.foldlM_cons, failed]
  rfl

end PublicNoise

run_cmd do
  for decl in [``PublicNoise.published_plane, ``PublicNoise.channel_input,
      ``PublicNoise.consumes_plan, ``PublicNoise.consumed_observation,
      ``PublicNoise.first_refusal] do
    for axiomName in ← Lean.collectAxioms decl do
      unless [``propext, ``Classical.choice, ``Quot.sound].contains axiomName do
        Lean.throwError m!"unexpected axiom {axiomName} in {decl}"
