-- Appended to the shared UTF-8 string model by check.sh.
@[rust_fun "core::option::{core::option::Option<@T>}::and_then"]
def core.option.Option.and_then
  {T : Type _} {U : Type _} {F : Type _} (inst : core.ops.function.FnOnce F T (Option U))
  (input : Option T) (f : F) : Result (Option U) :=
  match input with
  | none => .ok none
  | some x => inst.call_once f x
