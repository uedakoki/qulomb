-- Exact represented coefficients. Use the same transcendental primitives
-- for the two projections. Device rounding and synchronization are separate.
private def primitives (f : Math) : Math :=
  {f with expI := fun a => (f.cos a, f.sin a)}

private def expected (f : Math) (cs : List Nat) (q n : Nat) (k : MetalEntry.Named) : Step := do
  if cs.isEmpty then throw .control
  if cs.any (· ≥ n) then throw .control
  if q ≥ n then throw .target
  let m := MetalEntry.coefficients id (fun x => (f.sin x, f.cos x)) f.invSqrtTwo k
  let cells := [m false false, m false true, m true false, m true true]
  return some (.inl (.controlled cs q (cells.map Prod.fst) (cells.map Prod.snd)))

private def matchesGate (name : String) (args : List Rat) (k : MetalEntry.Named) : Prop :=
  ∀ (f : Math) (shots : Bool) (n q : Nat) (cs : List Nat) (g : Gate),
    dispatch (primitives f) shots n
      {g with name := some name, controls := some cs, targets := some [q], params := some args} =
    expected f cs q n k

theorem controlled_rows (a : Rat) :
    matchesGate "MCX" [] .X ∧ matchesGate "MCY" [] .Y ∧ matchesGate "MCZ" [] .Z ∧
    matchesGate "MCH" [] .H ∧ matchesGate "MCS" [] .S ∧ matchesGate "MCSdag" [] .Sdag ∧
    matchesGate "MCT" [] .T ∧ matchesGate "MCTdag" [] .Tdag ∧
    matchesGate "MCSqrtX" [] .SqrtX ∧ matchesGate "MCSqrtXdag" [] .SqrtXdag ∧
    matchesGate "MCSqrtY" [] .SqrtY ∧ matchesGate "MCSqrtYdag" [] .SqrtYdag ∧
    matchesGate "MCRX" [a] (.Rx a) ∧ matchesGate "MCRY" [a] (.Ry a) ∧
    matchesGate "MCRZ" [a] (.Rz a) ∧ matchesGate "MCU1" [a] (.U1 a) := by
  repeat' apply And.intro
  all_goals unfold matchesGate; intros; rfl

#print axioms controlled_rows

private def namedGate (name : String) (args : List Rat) (k : MetalEntry.Named) : Prop :=
  ∀ (f : Math) (shots : Bool) (n q : Nat) (g : Gate),
    dispatch f shots n
      {g with name := some name, controls := some [], targets := some [q], params := some args} =
    (do
      if q ≥ n then throw .target
      return some (.inl (.named q k)))

theorem named_rows (a b c : Rat) :
    namedGate "X" [] .X ∧ namedGate "Y" [] .Y ∧ namedGate "Z" [] .Z ∧
    namedGate "H" [] .H ∧ namedGate "S" [] .S ∧ namedGate "Sdag" [] .Sdag ∧
    namedGate "T" [] .T ∧ namedGate "Tdag" [] .Tdag ∧
    namedGate "SqrtX" [] .SqrtX ∧ namedGate "SqrtXdag" [] .SqrtXdag ∧
    namedGate "SqrtY" [] .SqrtY ∧ namedGate "SqrtYdag" [] .SqrtYdag ∧
    namedGate "RX" [a] (.Rx a) ∧ namedGate "RY" [a] (.Ry a) ∧
    namedGate "RZ" [a] (.Rz a) ∧ namedGate "U1" [a] (.U1 a) ∧
    namedGate "U2" [a,b] (.U2 a b) ∧ namedGate "U3" [a,b,c] (.U3 a b c) := by
  repeat' apply And.intro
  all_goals unfold namedGate; intros; rfl

theorem structural_rows (f : Math) (shots : Bool) (n c d q r : Nat) (g : Gate)
    (hc : c < n) (hd : d < n) (hq : q < n) (hr : r < n) :
    let call := fun name cs qs => dispatch f shots n
      {g with name := some name, controls := some cs, targets := some qs, params := some []}
    call "Identity" [] [q] = .ok none ∧
    call "CNOT" [c] [q] = .ok (some (.inl (.cnot c q))) ∧
    call "CZ" [c] [q] = .ok (some (.inl (.cz c q))) ∧
    call "SWAP" [] [q,r] = .ok (some (.inl (.swap q r))) ∧
    call "TOFFOLI" [c,d] [q] = .ok (some (.inl (.toffoli c d q))) := by
  simp [dispatch, Nat.not_le.mpr hc, Nat.not_le.mpr hd, Nat.not_le.mpr hq, Nat.not_le.mpr hr,
    Pure.pure, Except.pure]

theorem pauli_rows (f : Math) (shots : Bool) (n : Nat) (qs : List Nat) (a : Rat)
    (g : Gate) (labels : List String) (valid : g.ids.mapM label = .ok labels)
    (len : labels.length = qs.length) (nonempty : qs.isEmpty = false)
    (bounds : qs.any (· ≥ n) = false) :
    let call := fun name args => dispatch f shots n
      {g with name := some name, controls := some [], targets := some qs, params := some args}
    call "Pauli" [] = .ok (some (.inl (.pauli qs labels none))) ∧
    call "PauliRotation" [a] = .ok (some (.inl (.pauli qs labels (some a)))) := by
  simp [dispatch, valid, len, nonempty, bounds, Except.bind, Bind.bind, Pure.pure, Except.pure]

theorem matrix_row (f : Math) (shots : Bool) (n : Nat) (qs : List Nat) (g : Gate)
    (bounds : qs.any (· ≥ n) = false) (rows : g.rows.length = 2^qs.length)
    (cols : g.rows.any (fun r => r.length != 2^qs.length) = false)
    (dtype : (g.dtype == .tooWide) = false) :
    dispatch f shots n {g with
      name := some "UnitaryMatrix", controls := some [],
      targets := some qs, matrixPresent := true} =
    .ok (some (.inl (.dense true (!(g.dtype == .float32 || g.dtype == .complex64))
      qs g.rows.flatten))) := by
  simp [dispatch, bounds, rows, cols, dtype, Pure.pure, Except.pure]

#print axioms named_rows
#print axioms structural_rows
#print axioms pauli_rows
#print axioms matrix_row

-- Unbound gates must pass through the binder first. Measurement uses
-- the shot-only route; an SDK permutation requires multiple native calls.
theorem separate_routes (f : Math) (n : Nat) (g : Gate) (qs : List Nat) :
    let call := fun name shots => dispatch f shots n {g with name := some name, targets := some qs}
    call "Measurement" false = .error .unsupported ∧
    call "Measurement" true = .ok (some (.inr (qs,g.bits))) ∧
    call "Permutation" false = .error .needsExpansion ∧
    call "ParametricRX" false = .error .unsupported ∧
    call "ParametricRY" false = .error .unsupported ∧
    call "ParametricRZ" false = .error .unsupported ∧
    call "ParametricPauliRotation" false = .error .unsupported := by
  repeat' apply And.intro
  all_goals rfl

#print axioms separate_routes

-- A single convert_gate call on the current builder, with no final build.
def appendOne (p : AppendEffects G E) (emit : A × Nat → G) (live : List G)
    (step : Except Fault (Option A)) : Except (Fault ⊕ E) (List G) := do
  let some x ← step.mapError Sum.inl | return live
  let g := emit (x,live.length)
  let _ ← (admit p g live).mapError Sum.inr
  return live ++ [g]

-- The same live prefix and first rejection are observable on either route.
theorem sequential (p : AppendEffects G E) (emit : A × Nat → G) (live : List G)
    (xs : List (Except Fault (Option A))) :
    xs.foldlM (appendOne p emit) live =
      (scan p emit live xs).map (fun ys => live ++ (ys.zipIdx live.length).map emit) := by
  induction xs generalizing live with
  | nil => simp [Except.map, scan]; rfl
  | cons x rest ih =>
    rw [List.foldlM_cons]
    cases x with
    | error => rfl
    | ok v =>
      cases v with
      | none => exact ih live
      | some a =>
        cases h : admit p (emit (a,live.length)) live with
        | error => simp [appendOne, scan, h, Except.mapError, Except.bind, Except.map, Bind.bind]
        | ok =>
          simp [appendOne, scan, h, Except.mapError, Except.bind, Bind.bind, Pure.pure, Except.pure]
          rw [ih]
          cases scan p emit (live ++ [emit (a,live.length)]) rest <;>
            simp [Except.map, List.zipIdx_cons]

#print axioms sequential

-- Instantiating the observation with execution preserves every result of a
-- common interpreter, without assuming that distinct gate programs commute.
theorem fixed_action {R : Type} (math : Math) (n : Nat) (gates : List Gate)
    (p : AppendEffects G E) (emit : NativeCall.Method × Nat → G) (observe : List G → R)
    (ys : List NativeCall.Method)
    (ok : scan p emit [] (gates.map (stateStep ∘ dispatch math false n)) = .ok ys) :
    ((gates.map (stateStep ∘ dispatch math false n)).foldlM (appendOne p emit) []).map observe =
      .ok (observe (ys.zipIdx.map emit)) := by
  rw [sequential, ok]
  rfl

#print axioms fixed_action
