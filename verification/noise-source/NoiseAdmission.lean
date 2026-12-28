namespace NoiseAdmission

/-- The live resolver objects may share a payload owner. Reuse the
    materialized value by identity, not by a name/hash of its contents. -/
def firstOwners (seen : List Nat) : List Nat → List Nat
  | [] => []
  | id :: rest =>
      if id ∈ seen then firstOwners seen rest else id :: firstOwners (id :: seen) rest

theorem firstOwners_members (id : Nat) (seen xs : List Nat) :
    id ∈ firstOwners seen xs ↔ id ∈ xs ∧ id ∉ seen := by
  induction xs generalizing seen with
  | nil => simp [firstOwners]
  | cons x xs ih =>
    simp only [firstOwners]
    split
    · rw [ih]; simp_all <;> grind
    · rw [List.mem_cons, ih]; simp_all <;> grind

theorem firstOwners_unique (seen xs : List Nat) : (firstOwners seen xs).Nodup := by
  induction xs generalizing seen with
  | nil => simp [firstOwners]
  | cons x xs ih =>
    simp only [firstOwners]
    split
    · exact ih seen
    · apply List.nodup_cons.mpr
      refine ⟨?_, ih (x :: seen)⟩
      intro membership
      exact ((firstOwners_members x (x :: seen) xs).mp membership).2 (by simp)

/-- Borrowed payloads have charge zero. The native bridge, in contrast,
    owns a matrix copy for every placement, including repeated owners. -/
def accountedAdapter (cost : Nat → Nat) (ids : List Nat) :=
  ((firstOwners [] ids).map cost).sum

def accountedBridge (cost : Nat → Nat) (ids : List Nat) :=
  (ids.map cost).sum

theorem bridge_every_application (cost : Nat → Nat) (beforeRows afterRows : List Nat) (key : Nat) :
    accountedBridge cost (beforeRows ++ key :: afterRows) =
      accountedBridge cost beforeRows + cost key + accountedBridge cost afterRows := by
  simp [accountedBridge, List.sum_append, Nat.add_assoc]

abbrev Placement := Nat × List Nat × Nat

def nativePlacements (plans : List Placement) (lookup : Nat → M) :=
  (if sourceForward then plans else plans.reverse).map fun (boundary, targets, key) =>
    (boundary, targets, lookup key)

theorem placement_at (plans : List Placement) (lookup : Nat → M) (i : Nat)
    (boundary : Nat) (targets : List Nat) (key : Nat)
    (atI : plans[i]? = some (boundary, targets, key)) :
    (nativePlacements plans lookup)[i]? = some (boundary, targets, lookup key) := by
  simp [nativePlacements, sourceForward, List.getElem?_map, atI]

/-- Subtract the bridge only once the nonnegative total fits. This is the
    integer model after the actual checked usize operations have succeeded. -/
theorem budget_equivalence (native bridge limit : Nat) (covered : bridge ≤ limit) :
    native + bridge ≤ limit ↔ native ≤ limit - bridge := by omega

theorem allowed_preserves_requested_bytes (native bridge limit : Nat)
    (fits : native + bridge ≤ limit) :
    native ≤ limit - bridge ∧ (limit - bridge) + bridge = limit := by omega

def runStages (step : Stage → Except E Unit) (stages : List Stage) : Except E Unit :=
  stages.foldlM (fun () stage => step stage) ()

theorem density_quota_stops (step : Stage → Except E Unit) (failure : E)
    (planned : step .plan = .ok ()) (refused : step .quota = .error failure) :
    runStages step sourceDensity = .error failure := by
  simp [runStages, sourceDensity, planned, refused]; rfl

theorem trajectory_plan_stops (step : Stage → Except E Unit) (failure : E)
    (refused : step .plan = .error failure) :
    runStages step sourceTrajectory = .error failure := by
  simp [runStages, sourceTrajectory, refused]; rfl

#print axioms firstOwners_members
#print axioms firstOwners_unique
#print axioms bridge_every_application
#print axioms placement_at
#print axioms budget_equivalence
#print axioms allowed_preserves_requested_bytes
#print axioms density_quota_stops
#print axioms trajectory_plan_stops

end NoiseAdmission
