import CpuTerminalCall
import SamplerJoin

namespace DistributionCpu
open CpuTerminalCall DistributionSampler CompactProducer CompactConsumer TerminalBatch TerminalRoutes

-- The simulator returns planes for the converted circuit width. In particular
-- a request cannot pair a valid result with metadata for a different circuit.
structure Device (B E : Type) where
  width : B → Nat
  execute : (b : B) → Except E (Planes (width b))
  selectError : Nat → E
  tooMany : Nat → E
  encode : B → Metadata → Nat → Except E Unit
  sparse : Bool
  dense : Bool

variable {S A B E : Type}

def rows (n : Nat) (chosen : List Nat) :=
  denseRows 0 (TerminalHistogram.counts (2^n) chosen)

def produceWith {R : Nat → Type} (crc : Checksum) (cpu : Device B E)
    (run : (b : B) → Except E (R (cpu.width b)))
    (choose : {n : Nat} → R n → BitVec 32 → Nat → Except Nat Nat) (b : B) (req : Metadata)
    (seed : BitVec 32) : Native E :=
  match run b with
  | .error e => .failed e
  | .ok read =>
    match (List.range req.shots).mapM (choose read seed) with
    | .error e => .failed (cpu.selectError e)
    | .ok selected =>
      let rs := rows (cpu.width b) selected
      if rs.length > 2^24 then .failed (cpu.tooMany rs.length)
      else match cpu.encode b req rs.length with
      | .error e => .failed e
      | .ok () => .frame ⟨encodeFrame crc (sourceFrameFields req rs),cpu.sparse,cpu.dense⟩

def standardWith {R : Nat → Type} (crc : Checksum) (cpu : Device B E)
    (run : (b : B) → Except E (R (cpu.width b)))
    (choose : {n : Nat} → R n → BitVec 32 → Nat → Except Nat Nat) (p : Ports S A B E)
    (s : S × Nat) (a : A) (shots : Nat) :=
  submit crc {p with device := "cpu", f64 := false, native := produceWith crc cpu run choose}
    cpu.width s (a,shots)

def standard (crc : Checksum) (cpu : Device B E) :=
  standardWith (R := Planes) (S := S) (A := A) crc cpu cpu.execute
    (fun read => pick true (sourcePairs read))

-- The first failing shot is reconstructed from the traversal itself.
private theorem first_error (select : Nat → Except Nat Nat) (ids : List Nat) (e : Nat)
    (failed : ids.mapM select = .error e) :
    ∃ prior i tail keys, ids = prior ++ i :: tail ∧ prior.mapM select = .ok keys ∧
      select i = .error e := by
  induction ids with
  | nil => cases failed
  | cons i rest ih =>
    rw [List.mapM_cons] at failed
    cases h : select i <;> rw [h] at failed
    · cases failed; exact ⟨[],i,rest,[],rfl,rfl,h⟩
    cases t : rest.mapM select <;> rw [t] at failed
    · cases failed
      obtain ⟨prior,bad,tail,keys,eq,good,stop⟩ := ih t
      exact ⟨i::prior,bad,tail,_::keys,by rw [eq]; rfl,
        by rw [List.mapM_cons,h,good]; rfl,stop⟩
    contradiction

open NativeCpuTrajectory

-- The range proof concerns Qulomb's scanner and last-positive fallback.
-- It does not require the represented mass to equal a particular scale.
private theorem within_first {F : Type} (sub : F → F → F) (pos : F → Bool)
    (lt le : F → F → Bool) (t : F) (xs : List F) (i : Nat)
    (picked : first sub pos lt le t xs = some i) : i < xs.length := by
  induction xs generalizing t i with
  | nil => cases picked
  | cons x xs ih =>
    rw [first] at picked
    split at picked
    · cases picked; simp
    · obtain ⟨j,h,rfl⟩ := Option.map_eq_some_iff.mp picked
      exact Nat.succ_lt_succ (ih _ _ h)

theorem terminal_range {F E : Type} (finite nonnegative positive : F → Bool)
    (mul sub : F → F → F) (lt le : F → F → Bool) (sum : List F → F)
    (leaf root empty overflow : E) (tick : F) (ws : List F) (k : Nat)
    (ok : terminal finite nonnegative positive mul sub lt le sum leaf root empty overflow tick ws =
      .ok k) : k < ws.length := by
  unfold terminal at ok
  split at ok <;> try contradiction
  dsimp only at ok
  split at ok <;> try contradiction
  simp only [resolve] at ok
  cases hit : first sub positive lt le (mul tick (sum ws)) ws with
  | some i =>
    rw [hit] at ok
    change key overflow i = .ok k at ok
    unfold key at ok
    split at ok <;> cases ok
    exact within_first _ _ _ _ _ _ _ hit
  | none =>
    rw [hit] at ok
    cases last : ws.zipIdx.reverse.find? (fun row => positive row.1) with
    | none => rw [last] at ok; cases ok
    | some row =>
      rw [last] at ok
      change key overflow row.2 = .ok k at ok
      unfold key at ok
      split at ok <;> cases ok
      exact List.snd_lt_of_mem_zipIdx (List.mem_reverse.mp (List.mem_of_find?_eq_some last))

theorem keys_range {n : Nat} (select : Nat → Except Nat Nat)
    (bounded : ∀ i k, select i = .ok k → k < 2^n)
    (ids ks : List Nat) (ok : ids.mapM select = .ok ks) :
    ks.length = ids.length ∧ ∀ k ∈ ks, k < 2^n := by
  have paired := List.mapM_eq_ok_iff_forall₂.mp ok
  refine ⟨paired.length_eq.symm,?_⟩
  clear ok
  induction paired with
  | nil => simp
  | cons h _ ih => exact List.forall_mem_cons.mpr ⟨bounded _ _ h,ih⟩

theorem keys_valid {n : Nat} (read : Planes n) (seed : BitVec 32) (ids ks : List Nat)
    (ok : ids.mapM (pick true (sourcePairs read) seed) = .ok ks) :
    ks.length = ids.length ∧ ∀ k ∈ ks, k < 2^n := by
  refine keys_range _ ?_ ids ks ok
  intro i k h
  have bounded := terminal_range _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ h
  simpa only [CpuGrid.weights,sourcePairs,List.length_map,List.length_ofFn] using bounded

theorem callWith {R : Nat → Type} (crc : Checksum) (cpu : Device B E)
    (run : (b : B) → Except E (R (cpu.width b)))
    (choose : {n : Nat} → R n → BitVec 32 → Nat → Except Nat Nat)
    (valid : ∀ {n} (read : R n) seed (ids ks : List Nat), ids.mapM (choose read seed) = .ok ks →
      ks.length = ids.length ∧ ∀ k ∈ ks, k < 2^n) (p : Ports S A B E)
    (s : S × Nat) (a : A) (shots : Nat) (pos : 0 < shots) (fits : shots < 2^32) :
    let out := standardWith crc cpu run choose p s a shots
    let seed := (p.seed s.1).1
    match p.convert a with
    | .error e => out = (s,.error (.upstream e))
    | .ok b =>
      let n := cpu.width b
      let req : Metadata := ⟨1,n,shots⟩
      out.1 = ((p.seed s.1).2,s.2+1) ∧
      match run b with
      | .error e => out.2 = .error (.upstream e)
      | .ok read =>
        let choices := (List.range shots).mapM (choose read seed)
        (match choices with
        | .error e => out.2 = .error (.upstream (cpu.selectError e)) ∧
            ∃ prior i tail vs, List.range shots = prior ++ i :: tail ∧
              prior.mapM (choose read seed) = .ok vs ∧
              choose read seed i = .error e
        | .ok ks =>
          let rs := rows n ks
          if rs.length > 2^24 then out.2 = .error (.upstream (cpu.tooMany rs.length))
          else match cpu.encode b req rs.length with
          | .error e => out.2 = .error (.upstream e)
          | .ok () =>
            let raw := encodeFrame crc (sourceFrameFields req rs)
            (∀ why, out.2 = .error (.decode why) ↔ Rejected crc ⟨raw,cpu.sparse,cpu.dense⟩ req why) ∧
            (0 < n → n ≤ 63 → ∃ pub : Public, pub.1.sum = shots ∧
              (∀ k, pub.2 k = if ks.count k = 0 then none else some (ks.count k)) ∧
              out.2 = if !cpu.sparse then .error (.decode (.codec .sparseAllocation))
                else if !cpu.dense then .error (.decode .denseAllocation) else .ok pub)) := by
  intro out seed
  have route : sourceStandard "cpu" false shots .ok = [.convert,.nextNativeSeed,.nativeCount] := by
    have host : ¬ shots > hostLimit := by unfold hostLimit; omega
    have within : shots ≤ nativeLimit := by unfold nativeLimit; omega
    simp [sourceStandard,sourceNativeDevices,Nat.ne_of_gt pos,host,within]
  simp only [out,standardWith,submit,job,sample,route,Nat.ne_of_gt pos,Bool.false_eq_true,
    show Action.invalidShotCount ∉ [Action.convert,.nextNativeSeed,.nativeCount] by decide,
    show Action.nextNativeSeed ∈ [Action.convert,.nextNativeSeed,.nativeCount] by decide,↓reduceIte]
  cases p.convert a with
  | error => rfl
  | ok b =>
    simp only [produceWith,Except.toOption,Option.map,Option.getD]
    cases run b with
    | error => exact ⟨rfl,rfl⟩
    | ok read =>
      simp only
      generalize hc : (List.range shots).mapM (choose read seed) = choices
      constructor
      · cases choices with
        | error => rfl
        | ok ks =>
          by_cases large : (rows (cpu.width b) ks).length > 2^24
          · simp only [large,↓reduceIte]
          simp only [large,↓reduceIte]
          cases cpu.encode b ⟨1,cpu.width b,shots⟩ (rows (cpu.width b) ks).length <;> rfl
      cases choices with
      | error e => exact ⟨rfl,first_error _ _ _ hc⟩
      | ok ks =>
        by_cases large : (rows (cpu.width b) ks).length > 2^24
        · simp only [large,↓reduceIte]
        simp only [large,↓reduceIte]
        cases cpu.encode b ⟨1,cpu.width b,shots⟩ (rows (cpu.width b) ks).length with
        | error => rfl
        | ok =>
          constructor
          · intro why
            rw [rejected_iff]
            simp only
            generalize consume actual crc _ _ _ _ = reply
            cases reply <;> simp [Except.mapError]
          · intro positive width
            obtain ⟨len,bounds⟩ := valid read seed _ ks hc
            rw [List.length_range] at len
            obtain ⟨pub,ok,mass,keys⟩ := chosen_public crc ⟨1,cpu.width b,shots⟩ ks
              bounds len fits pos positive width (.inl rfl) (Nat.le_of_not_lt large)
            refine ⟨pub,mass,keys,?_⟩
            simp only [rows] at ok ⊢
            rw [allocations _ _ _ _ ok]
            cases cpu.sparse <;> cases cpu.dense <;> rfl

theorem call (crc : Checksum) (cpu : Device B E) (p : Ports S A B E)
    (s : S × Nat) (a : A) (shots : Nat) (pos : 0 < shots) (fits : shots < 2^32) :
    let out := standard crc cpu p s a shots
    let seed := (p.seed s.1).1
    match p.convert a with
    | .error e => out = (s,.error (.upstream e))
    | .ok b =>
      let n := cpu.width b
      let req : Metadata := ⟨1,n,shots⟩
      out.1 = ((p.seed s.1).2,s.2+1) ∧
      match cpu.execute b with
      | .error e => out.2 = .error (.upstream e)
      | .ok read =>
        let choices := (List.range shots).mapM (pick true (sourcePairs read) seed)
        (match choices with
        | .error e => out.2 = .error (.upstream (cpu.selectError e)) ∧
            ∃ prior i tail vs, List.range shots = prior ++ i :: tail ∧
              prior.mapM (pick true (sourcePairs read) seed) = .ok vs ∧
              pick true (sourcePairs read) seed i = .error e
        | .ok ks =>
          let rs := rows n ks
          if rs.length > 2^24 then out.2 = .error (.upstream (cpu.tooMany rs.length))
          else match cpu.encode b req rs.length with
          | .error e => out.2 = .error (.upstream e)
          | .ok () =>
            let raw := encodeFrame crc (sourceFrameFields req rs)
            (∀ why, out.2 = .error (.decode why) ↔ Rejected crc ⟨raw,cpu.sparse,cpu.dense⟩ req why) ∧
            (0 < n → n ≤ 63 → ∃ pub : Public, pub.1.sum = shots ∧
              (∀ k, pub.2 k = if ks.count k = 0 then none else some (ks.count k)) ∧
              out.2 = if !cpu.sparse then .error (.decode (.codec .sparseAllocation))
                else if !cpu.dense then .error (.decode .denseAllocation) else .ok pub)) ∧
        ((masses read).sum = 2^53 → 0 < n → n ≤ 63 →
          let ks := keys read seed shots
          let rs := rows n ks
          choices = .ok ks ∧ (rs.length ≤ 2^24 → cpu.encode b req rs.length = .ok () →
            cpu.sparse = true → cpu.dense = true →
            ∃ pub, out.2 = .ok pub ∧ pub.1.sum = shots ∧ ∀ k, pub.2 k =
              if ks.count k = 0 then none else some (ks.count k))) := by
  intro out seed
  have result := callWith (R := Planes) crc cpu cpu.execute
    (fun read => pick true (sourcePairs read)) keys_valid p s a shots pos fits
  cases conv : p.convert a <;> rw [conv] at result
  · exact result
  rename_i b
  refine ⟨result.1,?_⟩
  have answer := result.2
  cases ran : cpu.execute b <;> rw [ran] at answer
  · exact answer
  rename_i read
  refine ⟨answer,?_⟩
  intro unit positive width
  obtain ⟨_,used,_⟩ := public_call read true seed shots crc unit positive width pos fits
  refine ⟨used,?_⟩
  intro cap encoded sparse dense
  dsimp only at answer
  rw [used] at answer
  simp only [ite_eq_right (Nat.not_lt.mpr cap),encoded] at answer
  obtain ⟨pub,mass,frequency,ok⟩ := answer.2 positive width
  simp only [sparse,dense,Bool.not_true,Bool.false_eq_true,↓reduceIte] at ok
  exact ⟨pub,ok,mass,frequency⟩

#print axioms callWith
#print axioms call
end DistributionCpu
