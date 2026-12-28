import MetalStorage
import MetalJoin

namespace DistributionMetalBorrow
open MetalEntry MetalNumeric MetalInterval MetalOrigin GateRoundoff
open DistributionSampler DistributionMetal TerminalPayload CompactProducer
noncomputable section

variable {n : Nat} {S A : Type}
abbrev Subject (n : Nat) := NativeIdeal.Input (List Source) (Start (2^n))

def lower (arg : List Source × Option (Start (2^n))) : Circuit :=
  ⟨n,arg.1,true,arg.2.getD .zero⟩

-- The terminal kernel takes the two handles directly, without registration
-- or a host read. Its source snapshot is the end of this circuit dispatch.
def terminal (s : Storage) (g : Nat) (rt : Runtime) (a : Arithmetic)
    (arg : List Source × Option (Start (2^n))) : Except Fault JointMeasurement.State :=
  let c := lower arg
  (raw rt a c).map fun (live : Live Frame Handle) =>
    let pair := MetalInterval.active live.owners
    let cell := s.cell (schedule (build a c)).length g s.client
    fun i => (cell (s.id pair.1) i,cell (s.id pair.2) i)

theorem sampled (s : Storage) (g : Nat) (rt : Runtime) (a : Arithmetic)
    (crc : Checksum) (base : Device (List Source) (Start (2^n)) Fault)
    (p : Ports S A (Subject n) Fault) (cursor : S × Nat) (subject : A)
    (shots : Nat) (positive : 0 < shots) (limit : shots < 2^32) :
    let dev := {base with generation := g, width := fun _ => n, execute := terminal s g rt a}
    submit crc (ports crc dev p) (width dev) cursor (subject,shots) =
      response crc dev p cursor subject shots ∧
    ∀ input, p.convert subject = .ok input →
      let arg := NativeIdeal.request input
      let c := lower arg
      let mem := s.execution g
      match raw rt a c with
      | .error e => dev.execute arg = .error e
      | .ok live =>
        let pair := MetalInterval.active live.owners
        let stop := (schedule (build a c)).length
        dev.execute arg = .ok (snapshot (mem stop) pair) ∧
        ∀ f, Rate f → domain f.radius a c →
          Uploaded (build a c) (MetalEntry.input c) (mem 0) →
          LocalDevice rt f mem (build a c) a (initial c) (schedule (build a c)) →
          DistributionRun.Written a rt c f mem pair := by
  intro dev
  refine ⟨wire crc dev p cursor subject shots positive limit,?_⟩
  intro input _ arg c mem
  cases h : raw rt a c with
  | error e => simp only [dev,terminal,show raw rt a (lower arg) = _ from h,Except.map]
  | ok live =>
    refine ⟨?_,fun f rate domain copy localOps =>
      DistributionRun.buffers a rt c f live h rate domain mem copy localOps⟩
    simp only [dev,terminal,show raw rt a (lower arg) = _ from h,Except.map]
    rfl

#print axioms sampled
end
end DistributionMetalBorrow
