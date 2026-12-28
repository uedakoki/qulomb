import MeasurementSeed
import RngUpdate.Funs

open Aeneas Aeneas.Std
theorem actual_advance_refines (seed : U64) : ∃ next : U64,
    QulombRng.simulator.cpu.sampling.advance_rng seed = .ok next ∧
    next.bv = MeasurementSeed.advance seed.bv := by
  refine ⟨core.num.U64.wrapping_add (core.num.U64.wrapping_mul seed 6364136223846793005#u64) 1#u64, ?_, ?_⟩
  · simp [QulombRng.simulator.cpu.sampling.advance_rng, lift]
  · simp [MeasurementSeed.advance]
    change seed.bv * 6364136223846793005#64 = 6364136223846793005#64 * seed.bv
    exact BitVec.mul_comm _ _

#print axioms actual_advance_refines

theorem actual_seed_for_tick (q low : Nat) (hq : q < 2 ^ 53) (hl : low < 2048) :
    ∃ next : U64,
      QulombRng.simulator.cpu.sampling.advance_rng ⟨MeasurementSeed.seedForTick q low⟩ = .ok next ∧
      next.bv.toNat / 2048 = q ∧ next.bv.toNat % 2048 = low := by
  obtain ⟨next, hresult, hbits⟩ := actual_advance_refines ⟨MeasurementSeed.seedForTick q low⟩
  exact ⟨next, hresult, by rw [hbits]; exact MeasurementSeed.grid_seed q low hq hl⟩

theorem actual_all_seeds_for_tick (q : Nat) (seed next : U64)
    (hr : QulombRng.simulator.cpu.sampling.advance_rng seed = .ok next)
    (hq : next.bv.toNat / 2048 = q) :
    MeasurementSeed.seedForTick q (next.bv.toNat % 2048) = seed.bv := by
  obtain ⟨actual, ha, hb⟩ := actual_advance_refines seed
  rw [hr] at ha
  have he : next = actual := Result.ok_injective ha
  rw [he, hb] at hq ⊢
  exact MeasurementSeed.all_seeds_for_tick q seed.bv hq

#print axioms actual_seed_for_tick
#print axioms actual_all_seeds_for_tick
