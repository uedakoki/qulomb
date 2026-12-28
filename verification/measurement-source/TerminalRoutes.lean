import TerminalRouteSource

namespace TerminalRoutes

inductive Reply where
  | ok | unsupported (code : Option String) | other
  deriving DecidableEq

inductive Action where
  | convert | nextNativeSeed | nativeCount | nativeIdeal | probability | multinomial
  | hostWeights | pythonWeights | invalidShotCount | propagate
  deriving DecidableEq

def sourceStandard (device : String) (f64 : Bool) (shots : Nat) (reply : Reply) : List Action :=
  if shots = 0 then []
  else if shots > hostLimit then [.invalidShotCount]
  else if device ∈ sourceNativeDevices ∧ ¬ (device = "cpu" ∧ f64) ∧ shots ≤ nativeLimit then
    [.convert, .nextNativeSeed, .nativeCount] ++
    match reply with
    | .ok => []
    | .unsupported code =>
      if code = some exactNativeUnavailable then [.probability, .multinomial] else [.propagate]
    | .other => [.propagate]
  else [.convert, .probability, .multinomial]

def sourceIdeal (device : String) (shots : Nat) : List Action :=
  if shots = 0 then []
  else if device = "metal" ∧ shots ≤ idealLimit then [.convert, .nativeIdeal]
  else if shots > hostLimit then [.invalidShotCount]
  else if device = "metal" then [.convert, .probability, .pythonWeights]
  else [.convert, .probability, .hostWeights]

theorem empty_draws_no_work (device : String) (f64 : Bool) (reply : Reply) :
    sourceStandard device f64 0 reply = [] ∧ sourceIdeal device 0 = [] := by
  simp [sourceStandard, sourceIdeal]

theorem native_standard_fallback_code
    (device : String) (f64 : Bool) (shots : Nat) (reply : Reply)
    (native : device = "cpu" ∨ device = "metal") (mode : ¬ (device = "cpu" ∧ f64))
    (positive : 0 < shots) (width : shots ≤ 2^32 - 1) :
    Action.multinomial ∈ sourceStandard device f64 shots reply ↔
      reply = .unsupported (some "native_sampler_unavailable") := by
  have cpuOrMetal : device ∈ sourceNativeDevices := by simpa [sourceNativeDevices] using native
  have hostFits : shots ≤ hostLimit := by simp only [hostLimit]; omega
  have nativeFits : shots ≤ nativeLimit := by exact width
  have nZero : shots ≠ 0 := by omega
  simp [sourceStandard, cpuOrMetal, nZero, mode, nativeFits, hostFits, exactNativeUnavailable,
    Nat.not_lt_of_ge]
  cases reply with
  | ok => decide
  | other => decide
  | unsupported code =>
    by_cases ok : code = some "native_sampler_unavailable" <;> simp [ok]

theorem host_paths_do_not_consume_native_seed
    (shots : Nat) (positive : 0 < shots) (fits : shots ≤ 2^63 - 1) (reply : Reply) :
    sourceStandard "cpu" true shots reply = [.convert, .probability, .multinomial] ∧
    sourceStandard "cuda" false shots reply = [.convert, .probability, .multinomial] := by
  have nZero : shots ≠ 0 := by omega
  have h : ¬ shots > hostLimit := Nat.not_lt_of_ge fits
  simp [sourceStandard, sourceNativeDevices, nZero, h]

theorem wide_metal_standard_selects_probability (shots : Nat) (wide : 2^32 - 1 < shots)
    (fits : shots ≤ 2^63 - 1) (reply : Reply) :
    sourceStandard "metal" false shots reply = [.convert, .probability, .multinomial] := by
  have nonzero : shots ≠ 0 := by omega
  have nativeTooNarrow : ¬ shots ≤ nativeLimit := Nat.not_le_of_gt wide
  have hostFits : ¬ shots > hostLimit := Nat.not_lt_of_ge fits
  simp [sourceStandard, nonzero, nativeTooNarrow, hostFits]

theorem over_host_limit_does_not_try_backend (device : String) (f64 : Bool)
    (shots : Nat) (excess : 2^63 - 1 < shots) (reply : Reply) :
    sourceStandard device f64 shots reply = [.invalidShotCount] := by
  have nonzero : shots ≠ 0 := by omega
  have tooWide : shots > hostLimit := excess
  simp [sourceStandard, nonzero, tooWide]

theorem metal_ideal_width_routing (shots : Nat) (positive : 0 < shots) (host : shots ≤ 2^63 - 1) :
    sourceIdeal "metal" shots =
      if shots ≤ 2^24 then [.convert, .nativeIdeal] else [.convert, .probability, .pythonWeights] := by
  have nZero : shots ≠ 0 := by omega
  have h : ¬ shots > hostLimit := by exact Nat.not_lt_of_ge host
  simp [sourceIdeal, idealLimit, nZero, h]

#print axioms empty_draws_no_work
#print axioms native_standard_fallback_code
#print axioms host_paths_do_not_consume_native_seed
#print axioms wide_metal_standard_selects_probability
#print axioms over_host_limit_does_not_try_backend
#print axioms metal_ideal_width_routing
end TerminalRoutes
