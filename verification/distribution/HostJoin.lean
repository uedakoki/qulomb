import SamplerJoin
import DensityPayload

namespace DistributionHost
open DistributionSampler CompactProducer CompactConsumer TerminalRoutes TerminalBatch

-- The shared probability validator uses the payload dtype for this adapter.
-- The draw is an external call, including its post-failure generator state.
structure Backend (S B E : Type) where
  width : B → Nat
  execute : String → Bool → B → Except E (Nat → Rat × Rat)
  mul : Rat → Rat → Option Rat
  add : Rat → Rat → Option Rat
  admitted : Bool → Rat → Bool
  contract : DensityPayload.Failure E → E
  draw : S → Nat → List Rat → S × Except E (List Nat)

variable {S A B E : Type}

-- One invocation supplies both components. An invalid arithmetic response
-- remains a nonfinite cell for the existing host validator.
def weights (h : Backend S B E) (n : Nat) (v : Nat → Rat × Rat) : DensityPayload.Diagonal :=
  ⟨true,(List.range (2^n)).map fun i => do
    let re ← h.mul (v i).1 (v i).1
    let im ← h.mul (v i).2 (v i).2
    h.add re im⟩

def Backend.probability (h : Backend S B E) (device : String) (f64 : Bool) (b : B) :=
  (h.execute device f64 b).map fun v => (!f64,weights h (h.width b) v)

theorem from_execution (h : Backend S B E) (device : String) (f64 : Bool) (b : B)
    (v : Nat → Rat × Rat) (done : h.execute device f64 b = .ok v) :
    h.probability device f64 b = .ok (!f64,weights h (h.width b) v) ∧
    ∀ i < 2^(h.width b), (weights h (h.width b) v).cells[i]? = some (do
      let re ← h.mul (v i).1 (v i).1
      let im ← h.mul (v i).2 (v i).2
      h.add re im) := by
  refine ⟨by rw [Backend.probability,done]; rfl,?_⟩
  intro i hi
  simp [weights,hi]

#print axioms from_execution

def publish (counts : List Nat) : Public :=
  (counts,fun key => counts[key]?.filter (· > 0))

theorem positive (counts : List Nat) (k v : Nat) :
    (publish counts).2 k = some v ↔ (k,v) ∈ TerminalPayload.sparseRows 0 counts := by
  rw [TerminalPayload.sparse_exact]
  simp [publish,Option.filter_eq_some_iff]
  exact ⟨fun h => ⟨k,h.1,rfl,h.2⟩,by rintro ⟨i,h,rfl,pos⟩; exact ⟨h,pos⟩⟩

def host (h : Backend S B E) (device : String) (f64 : Bool)
    (s : S) (b : B) (req : Metadata) : S × Except E Public :=
  match h.probability device f64 b with
  | .error e => (s,.error e)
  | .ok (small,raw) =>
    match DensityPayload.validate (h.width b) (h.admitted small) raw with
    | .error e => (s,.error (h.contract e))
    | .ok ps =>
      let reply := h.draw s req.shots ps
      (reply.1,reply.2.map publish)

def Answer (h : Backend S B E) (p : Ports S A B E) (b : B) (shots : Nat)
    (s : S × Nat) (out : (S × Nat) × Except (Error E) Public) : Prop :=
  match h.probability p.device p.f64 b with
  | .error e => out = (s,.error (.upstream e))
  | .ok (small,raw) =>
    match DensityPayload.validate (h.width b) (h.admitted small) raw with
    | .error e => out = (s,.error (.upstream (h.contract e)))
    | .ok ps =>
      let draw := h.draw s.1 shots ps
      out.1 = (draw.1,s.2) ∧
      match draw.2 with
      | .error e => out.2 = .error (.upstream e)
      | .ok counts => ∃ pub, out.2 = .ok pub ∧ pub.1 = counts ∧
          ∀ k v, pub.2 k = some v ↔ (k,v) ∈ TerminalPayload.sparseRows 0 counts

private theorem answer (h : Backend S B E) (p : Ports S A B E)
    (s : S × Nat) (b : B) (req : Metadata) :
    let reply := host h p.device p.f64 s.1 b req
    Answer h p b req.shots s ((reply.1,s.2),reply.2.mapError Error.upstream) := by
  unfold Answer host
  cases h.probability p.device p.f64 b with
  | error => rfl
  | ok pair =>
    obtain ⟨small,raw⟩ := pair
    dsimp only
    cases DensityPayload.validate (E := E) (h.width b) (h.admitted small) raw with
    | error => rfl
    | ok ps =>
      dsimp only
      refine ⟨rfl,?_⟩
      cases (h.draw s.1 req.shots ps).2 with
      | error => rfl
      | ok counts => exact ⟨publish counts,rfl,rfl,positive counts⟩

-- Direct CPU f64, CUDA and wide requests retain the original generator.
-- Only the exact unavailable discriminator uses the post-seed generator.
theorem call (crc : Checksum) (h : Backend S B E) (p : Ports S A B E)
    (s : S × Nat) (a : A) (shots : Nat) (pos : 0 < shots) (fits : shots ≤ hostLimit) :
    let out := submit crc {p with host := host h p.device p.f64} h.width s (a,shots)
    match p.convert a with
    | .error e => out = (s,.error (.upstream e))
    | .ok b =>
      if p.device ∈ sourceNativeDevices ∧ ¬ (p.device = "cpu" ∧ p.f64) ∧ shots ≤ nativeLimit then
        let after := ((p.seed s.1).2,s.2+1)
        let req : Metadata := ⟨if p.f64 then 2 else 1,h.width b,shots⟩
        match p.native b req (p.seed s.1).1 with
        | .failed e => out = (after,.error (.upstream e))
        | .unavailable code e =>
          if code = some "native_sampler_unavailable" then Answer h p b shots after out
          else out = (after,.error (.upstream e))
        | .frame f => out = (after,(consume actual crc f.bytes req f.sparse f.dense).mapError Error.decode)
      else Answer h p b shots s out := by
  simp only [submit,job,sample,sourceStandard,Nat.ne_of_gt pos,Nat.not_lt_of_ge fits,↓reduceIte]
  by_cases native : p.device ∈ sourceNativeDevices ∧ ¬ (p.device = "cpu" ∧ p.f64) ∧ shots ≤ nativeLimit <;>
    simp only [native,↓reduceIte] <;> cases p.convert a <;> simp [Except.toOption,exactNativeUnavailable]
  · rename_i b
    cases p.native b ⟨if p.f64 then 2 else 1,h.width b,shots⟩ (p.seed s.1).1 with
    | failed | frame => rfl
    | unavailable code e =>
      by_cases c : code = some "native_sampler_unavailable" <;> simp [c]
      exact answer h p ((p.seed s.1).2,s.2+1) b ⟨1,h.width b,shots⟩
  · rename_i b
    exact answer h p s b ⟨1,h.width b,shots⟩

#print axioms call
#print axioms positive
end DistributionHost
