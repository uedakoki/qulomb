namespace VulkanRoutes
open DeviceAdmission

theorem selected (cmd : Command) (p : Precision) : scalar cmd p = p := by
  cases cmd <;> cases p <;> rfl

theorem allowed (cmd : Command) (p : Precision) (checks : GpuChecks)
    (ok : validateGpu checks .vulkan p = .ok ()) :
    shaderAllowed (scalar cmd p) checks.shaderFloat64Enabled = true ∧
    checks.arithmeticAndBuffer = true := by
  rw [selected]
  refine ⟨?_, precision_requires_usage checks .vulkan p ok⟩
  cases p with
  | f32 => rfl
  | f64 => simp [shaderAllowed, vulkan_f64_requires_enabled checks ok]
theorem ordered (transfer : Bool) :
    issued transfer = [.uploadReal, .uploadImag, .launch, .sync] ++
      if transfer then [.readReal, .readImag] else [] := rfl

theorem first_failed {E : Type} (perform : Step → Except E Unit) (transfer : Bool)
    (before after : List Step) (bad : Step) (e : E)
    (trace : issued transfer = before ++ bad :: after)
    (prefixOK : before.mapM perform = .ok (before.map (fun _ => ())))
    (failure : perform bad = .error e) :
    (issued transfer).mapM perform = .error e := by
  rw [trace, List.mapM_append, List.mapM_cons, prefixOK, failure]
  rfl

theorem shared_dispatch {α : Type} (op : Operation) (cmd : Command) (x : α)
    (b : Build) (fc : Bool) (d : Device) (p : Precision)
    (checks : Operation → Device → Precision → GpuChecks)
    (execute : Operation → Device → Precision → Except RuntimeStage α)
    (ok : dispatch b fc d p checks execute op = .ok x) :
    execute op d (scalar cmd p) = .ok x ∧
    (checks op d (scalar cmd p)).arithmeticAndBuffer = true ∧
    (d = .vulkan → shaderAllowed p (checks op d p).shaderFloat64Enabled = true) := by
  rw [selected]
  have valid := (dispatch_success op x ok).2.1
  refine ⟨(dispatch_success op x ok).2.2, precision_requires_usage _ _ _ valid, ?_⟩
  rintro rfl
  simpa only [selected] using (allowed cmd p _ valid).1

end VulkanRoutes
