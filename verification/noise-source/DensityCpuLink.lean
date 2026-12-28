import DensityJoin
import DensityCpuSource

namespace DensityCpuLink
open CpuDensityEstimateRun (Z Mat pack unpack slot replaceBits Channel)
open CpuDensityEstimateRun renaming star → adj
open CpuDensitySampler DensityFactory

-- The native block base clears all selected bits. The source deposits local
-- bit j at targets[j], whereas the estimator replaces existing bits in place.
def address (qs : List Nat) (i a : Nat) :=
  UnitaryProof.cpuInsert (NativeDensityCell.replaceBits i 0 qs) a (DensityCpuSource.targets qs)

theorem address_eq (qs : List Nat) (i a : Nat) (unique : qs.Nodup) :
    address qs i a = replaceBits qs i a := by
  unfold address DensityCpuSource.targets
  rw [UnitaryProof.same_cpu_gpu_columns _ unique, UnitaryProof.column_replacement]
  have bit (x q : Nat) : (x >>> q) &&& 1 = (x.testBit q).toNat := by
    rw [Nat.shiftRight_eq_div_pow,Nat.and_one_is_mod,Nat.testBit_eq_decide_div_mod_eq]
    rcases Nat.mod_two_eq_zero_or_one (x / 2^q) with h | h <;> simp [h]
  unfold NativeDensityCell.replaceBits replaceBits
  simp only [bit]
  suffices ∀ (start acc : Nat), (∀ q ∈ qs, acc.testBit q = i.testBit q) →
      (qs.zipIdx start).foldl (fun x (q,j) =>
        if (i.testBit q).toNat ≠ (a.testBit j).toNat then x ^^^ (1 <<< q) else x) acc =
      (qs.zipIdx start).foldl (fun x (q,j) =>
        if x.testBit q = a.testBit j then x else x ^^^ (1 <<< q)) acc from
    this 0 i (fun _ _ => rfl)
  induction qs with
  | nil => intros; rfl
  | cons q qs ih =>
    intro start acc same
    obtain ⟨outside, nd⟩ := List.nodup_cons.mp unique
    simp only [List.zipIdx_cons, List.foldl_cons, same q List.mem_cons_self]
    have eq : (if (i.testBit q).toNat ≠ (a.testBit start).toNat then acc ^^^ (1 <<< q) else acc) =
        (if i.testBit q = a.testBit start then acc else acc ^^^ (1 <<< q)) := by
      cases i.testBit q <;> cases a.testBit start <;> rfl
    rw [eq]
    apply ih nd
    intro k hk
    have neq : q ≠ k := by rintro rfl; contradiction
    split <;> simp [Nat.testBit_xor, Nat.shiftLeft_eq, neq, same k (List.mem_cons_of_mem _ hk)]

-- Scatter the row-major coefficients into a full-register operator. No
-- arbitrary extension or equality of full matrices is supplied by the caller.
def entry (k : Mat) (dim flat : Nat) := pack (k (flat / dim) (flat % dim))

def embed (qs : List Nat) (k : Mat) (i r : Nat) : Z :=
  let targets := DensityCpuSource.targets qs
  let d := 2^targets.length
  Kraus.total (List.range d) fun a =>
    (if r = address qs i a then 1 else 0) *
      entry k d (NativeCpuTrace.leftCoefficient d (NativeDensityCell.extractBits i targets) a)

theorem coefficients (k : Mat) (d row col a : Nat) (ha : a < d) :
    entry k d (NativeCpuTrace.leftCoefficient d row a) = pack (k row a) ∧
    adj (entry k d (NativeCpuTrace.rightCoefficient d col a)) =
      pack (DensityChannelBound.conj (k col a)) ∧
    NativeCpuTrace.sourceIndex d row a = row * d + a := by
  obtain ⟨hr,hc⟩ := GpuDensityExecution.row_major row a d ha
  obtain ⟨jr,jc⟩ := GpuDensityExecution.row_major col a d ha
  simp only [entry, NativeCpuTrace.leftCoefficient, NativeCpuTrace.rightCoefficient,
    NativeCpuTrace.sourceIndex, hr,hc,jr,jc]
  exact ⟨trivial,rfl,trivial⟩

def Legal (n : Nat) (qs : List Nat) := qs.Nodup ∧ ∀ q ∈ qs, q < n

theorem gather (n : Nat) (qs : List Nat) (k : Mat) (i : Nat) (v : Nat → Z)
    (legal : Legal n qs) (hi : i < 2^n) :
    Kraus.total (List.range (2^n)) (fun r => embed qs k i r * v r) =
      Kraus.total (Channel.indices qs) (fun a => pack (k (slot qs i) a) * v (replaceBits qs i a)) := by
  simp only [embed, DensityCpuSource.targets, Kraus.total_mul]
  rw [Kraus.exchange]
  apply Kraus.total_congr
  intro a ha
  have inside : address qs i a ∈ List.range (2^n) := by
    unfold address DensityCpuSource.targets
    rw [UnitaryProof.same_cpu_gpu_columns _ legal.1, UnitaryProof.column_replacement]
    exact List.mem_range.mpr (GpuDensityLayout.source_replace_in_register _ _ _ _ legal.2 hi)
  rw [← DensityJoin.cpu_slot, (coefficients k _ _ 0 a (List.mem_range.mp ha)).1]
  simp only [mul_assoc]
  rw [Kraus.select _ _ (fun r => pack (k (slot qs i) a) * v r) List.nodup_range,
    ite_eq_left inside, address_eq _ _ _ legal.1]

theorem star_zero : adj 0 = 0 := Z.ext rfl neg_zero
theorem star_add (a b : Z) : adj (a+b) = adj a + adj b := Z.ext rfl (neg_add _ _)
theorem star_mul (a b : Z) : adj (a*b) = adj a * adj b := by
  ext <;> simp [adj]; ring
theorem star_twice (a : Z) : adj (adj a) = a := Z.ext rfl (neg_neg _)

theorem local_branch (n : Nat) (qs : List Nat) (k : Mat) (x : Matrix Z)
    (i j : Nat) (legal : Legal n qs) (hi : i < 2^n) (hj : j < 2^n) :
    Kraus.branch (List.range (2^n)) adj (embed qs k) x i j =
      pack (DensityChannelBound.exactPair (Channel.indices qs) (Channel.right qs j k) fun c =>
        DensityChannelBound.exactPair (Channel.indices qs) (Channel.left qs i k) fun r =>
          unpack (x (replaceBits qs i r) (replaceBits qs j c))) := by
  let v := fun c => Kraus.total (List.range (2^n)) fun r => embed qs k i r * x r c
  have h := congrArg adj (gather n qs k j (fun c => adj (v c)) legal hj)
  simp only [GpuDensityExecution.total_star _ _ adj star_zero star_add, star_mul,
    star_twice] at h
  unfold Kraus.branch
  simp only [CpuDensityEstimateRun.dot]
  rw [show (fun c => v c * adj (embed qs k j c)) =
      (fun c => adj (embed qs k j c) * v c) by funext c; rw [mul_comm], h]
  apply Kraus.total_congr
  intro c _
  unfold v
  rw [gather n qs k i (fun r => x r (replaceBits qs j c)) legal hi]
  rfl

theorem local_channel (n : Nat) (qs : List Nat) (ch : Channel) (x : Matrix Z)
    (i j : Nat) (legal : Legal n qs) (hi : i < 2^n) (hj : j < 2^n) :
    Kraus.channel (List.range (2^n)) adj (ch.ops.map (embed qs)) x i j =
      pack (ch.ideal qs (fun r c => unpack (x r c)) i j) := by
  unfold Channel.ideal DensityChannelBound.branchExact Kraus.channel
  generalize ch.ops = ops
  induction ops with
  | nil => rfl
  | cons k ks ih =>
    rw [List.map_cons]
    change Kraus.branch _ _ _ _ _ _ + Kraus.total _ _ = _
    rw [local_branch _ _ _ _ _ _ legal hi hj, ih]
    simp only [List.map_cons, List.sum_cons]
    rfl

-- The concrete channel descriptor is used at every visit, including repeated
-- channels and terminal applications. Only local arithmetic residuals remain.
def concrete (cpu : Cpu G Channel Z N) : Cpu G Channel Z N :=
  {cpu with
    star := adj
    pair := fun x y => ⟨x,y⟩
    real := fun z => some z.re
    kraus := fun _ qs ch => ch.ops.map (embed qs)}

theorem local_destination (cpu : Cpu G Channel Z N) (p : Precision) (n b : Nat)
    (qs : List Nat) (ch : Channel) (x : Matrix Z) (i j : Nat)
    (legal : Legal n qs) (hi : i < 2^n) (hj : j < 2^n) :
    destination (concrete cpu) p (2^n) x (.inr (b,qs,ch)) i j =
      pack (ch.ideal qs (fun r c => unpack (x r c)) i j) +
        cpu.residual p x (.inr (b,qs,ch)) i j := by
  exact congrArg (· + _) (local_channel n qs ch x i j legal hi hj)

-- The native matrix owns only d × d cells. Retain the same total-function
-- extension outside it so even state-dependent residuals see the same input.
def step (cpu : Cpu G Channel Z N) (p : Precision) (n : Nat) (x : Matrix Z)
    (event : Event G Channel) : Matrix Z :=
  let next := destination (concrete cpu) p (2^n) x event
  match event with
  | .inl _ => next
  | .inr (_,qs,ch) => fun i j =>
    if i < 2^n ∧ j < 2^n then
      pack (ch.ideal qs (fun r c => unpack (x r c)) i j) + cpu.residual p x event i j
    else next i j

theorem fold_local (cpu : Cpu G Channel Z N) (p : Precision) (n : Nat)
    (xs : List (Event G Channel)) (x : Matrix Z)
    (legal : ∀ b qs ch, Sum.inr (b,qs,ch) ∈ xs → Legal n qs) :
    xs.foldl (destination (concrete cpu) p (2^n)) x = xs.foldl (step cpu p n) x := by
  induction xs generalizing x with
  | nil => rfl
  | cons e es ih =>
    rw [List.foldl_cons, List.foldl_cons, ih _ (fun b qs ch h => legal b qs ch (List.mem_cons_of_mem _ h))]
    congr 1
    cases e with
    | inl => rfl
    | inr a =>
      obtain ⟨b,qs,ch⟩ := a
      funext i j
      unfold step
      dsimp only
      split
      · next inside =>
          exact local_destination _ _ _ _ _ _ _ _ _ (legal b qs ch List.mem_cons_self) inside.1 inside.2
      · rfl

-- Both the public consumer and the exact-history corollary use the same
-- admitted request, native callback sequence, precision and channel copies.
theorem public_histories (r : Req G Planes P) (shots : Nat) (positive : 0 < shots)
    (h : Hooks G Planes P M Channel E N Z) (cpu : Cpu G Channel Z N) (host : Host E)
    (apps : List (App Channel)) (limit : Option Nat) (groups : List (List (App Channel)))
    (input : InputOK r) (admit : Admitted r h (inputPlanes r) apps limit)
    (size : groups.length = r.circuit.count+1)
    (queue : apps.map (fun a => (a.1,a)) = GpuDensityExecution.place 0 groups)
    (legal : ∀ b qs ch, Sum.inr (b,qs,ch) ∈ events r.circuit groups → Legal r.circuit.qubits qs)
    (drawOK : r.mode = .standard → DrawOK host shots
      (beforeDraw r host h.publicError h.missing
        (result (concrete cpu) (prepared r (inputPlanes r) apps limit) (events r.circuit groups)))) :
    let c := concrete cpu
    let q := prepared r (inputPlanes r) apps limit
    let xs := events r.circuit groups
    let basis := List.range (2^r.circuit.qubits)
    let final := xs.foldl (step cpu r.precision r.circuit.qubits) (start c q)
    let paths := (xs.map (DensityJoin.operators c r.precision)).foldl
      (fun vs ks => Kraus.paths basis ks vs) [vector c q.state]
    Outcome r shots host h.publicError h.missing
      (match execute commit c q xs with
       | .error e => .error e
       | .ok _ => reduceDiagonal c q (basis.map fun i => some (final i i).re))
      (run r shots (attach h c host)) ∧
    (cpu.initErr r.precision q.state = 0 →
      (∀ e ∈ xs, ∀ x, cpu.residual r.precision x e = 0) →
      ∀ m, execute ActualSampler.commit c q xs = .ok m →
        m = final ∧ final = Kraus.mix adj paths) := by
  have publicResult := public_sampler r shots positive h (concrete cpu) host apps limit groups
    input admit size queue drawOK
  dsimp only
  constructor
  · unfold result at publicResult
    simp only [prepared] at publicResult
    rw [fold_local cpu _ _ _ _ legal] at publicResult
    cases ex : execute commit (concrete cpu) (prepared r (inputPlanes r) apps limit)
        (events r.circuit groups) <;> simp only [prepared] at ex <;>
      rw [ex] at publicResult <;> exact publicResult
  · intro init exactStep m ok
    let c := concrete cpu
    let q := prepared r (inputPlanes r) apps limit
    let xs := events r.circuit groups
    change execute ActualSampler.commit c q xs = .ok m at ok
    unfold execute at ok
    cases setup : c.setup q <;> simp [setup, Bind.bind, Except.bind] at ok
    rcases visited : Schedule.visit (callback ActualSampler.commit c q.precision
      (2^q.circuit.qubits)) (start c q) xs with ⟨ret,last⟩
    rw [visited] at ok
    cases ret <;> simp [Pure.pure, Except.pure] at ok
    subst last
    have mix := (DensityJoin.histories c q xs m star_zero star_add star_mul init exactStep visited).1
    rw [current] at visited
    have eq := committed c q.precision _ xs _ m visited
    rw [← fold_local cpu _ _ _ _ legal]
    exact ⟨eq, eq.symm.trans mix⟩

run_cmd do
  for thm in [``coefficients, ``local_channel, ``public_histories] do
    let extra := (← Lean.collectAxioms thm).filter (!#[``propext, ``Classical.choice, ``Quot.sound].contains ·)
    unless extra.isEmpty do Lean.throwError m!"{thm}: unexpected axioms {extra}"
  Lean.logInfo "CPU density channel and public histories checked"

end DensityCpuLink
