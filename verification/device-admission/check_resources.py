"""Project the current request and lifetime operands into the shared host model."""

import json
import re
import subprocess
import sys
from pathlib import Path

import check_host_snapshot as host
import extract_prepared_handoff as prepared
from check_source import _compile
from extract_host_state_numbers import check_materialization, check_publication, lower
from extract_initial_state_handoff import _rust
from lower_gpu_density import extract, squash
from lower_gpu_shot_publication import _order

HERE = Path(__file__).resolve().parent
SIM = "crates/qulomb-core/src/simulator/"


def _targets(cuda: str) -> str:
    metal = _rust(host.ROOT, SIM + "metal/execution.rs", ("run_with_options_and_metrics_inner",))
    fields = {"re_handle": "real", "im_handle": "imag", "real": "real", "imag": "imag"}
    rows = []
    for route, body, receiver, owner in (
        ("metal32", metal, "execution.client", "execution"),
        ("cuda32", cuda, "context", "buffers"),
    ):
        ((first, second),) = re.findall(
            rf"sync_client\(&{re.escape(receiver)},&\[&{owner}\.(\w+),&{owner}\.(\w+)\],?\)\?;",
            squash(body),
        )
        rows.append(f"  | .{route} => some (b.client, b.{fields[first]}, b.{fields[second]})")
    return (
        prepared._lower_slots() + prepared._lower_release() + "open PreparedHandoffSource\n"
        "def immediateTarget (r : Route) (b : Buffers) : Option Target :=\n"
        + "  match r with\n  | .cpu32 | .cpu64 => none\n"
        + "\n".join(rows)
        + "\n"
    )


def _checkpoints(cuda: str, vulkan: str) -> str:
    cpu = _rust(host.ROOT, SIM + "cpu/execution.rs", ("execute_plan",))
    metal = _rust(
        host.ROOT,
        SIM + "metal/execution.rs",
        (
            "execute_plan_to_device_with_lifecycle_and_allocation",
            "run_with_options_and_metrics_inner",
        ),
    )
    cuda += _rust(host.ROOT, prepared.CUDA_EXEC, ("readback_statevector",))
    rows = []
    for name, body, sites in (
        (
            "cpu",
            cpu,
            {
                "invariant": "estimate.required_bytes()",
                "materialize": "plan.initial_state().materialize(",
                "dispatch": "match (state.precision(), plan.backend())",
                "return": "Ok(state)",
            },
        ),
        (
            "metal",
            metal,
            {
                "context": "metal_client()?;",
                "address": "validate_address_type(&client, state_address_type)?;",
                "pages": "preflight_execution_buffers(plan, len, limits)?;",
                "materialize": "plan.initial_state().materialize(len, options.precision)?;",
                "real": "create_buffer(&client, f32::as_bytes(state_re))?;",
                "imag": "create_buffer(&client, f32::as_bytes(state_im))?;",
                "dispatch": "if let PlanBackend::MetalFused(operations) = plan.backend()",
                "sync": "sync_client(",
                "readRe": "read_buffer(&execution.client, execution.re_handle)?;",
                "readIm": "read_buffer(&execution.client, execution.im_handle)?;",
                "return": "Ok(MetalRunResult {",
            },
        ),
        (
            "cuda",
            cuda,
            {
                "validate": "preflight_f32_request(&request)?;",
                "context": "self.initialize_client()?;",
                "pages": "preflight_device_allocations(&context, len, request.gates)?;",
                "upload": "resource::CudaStateBuffers::initialize_from_parts(",
                "scratch": "let mut scratch = if request.gates.iter().any(",
                "dispatch": "if let Some(operations) = request.fused_operations",
                "sync": "sync_client(",
                "readRe": ".read_one(buffers.real.clone())",
                "readIm": ".read_one(buffers.imag.clone())",
                "decode": "CudaStatevector::from_readback(",
            },
        ),
        (
            "vulkan",
            vulkan,
            {
                "address": "supports_address(AddressType::U32)",
                "pages": "preflight(&plan,",
                "materialize": "plan.initial_state().materialize(len, Precision::F32)?;",
                "real": "let re_handle = allocate(",
                "imag": "let im_handle = allocate(",
                "probabilities": "let probabilities = allocate(",
                "contributions": "let contributions = allocate(",
                "scalar": "let scalar = allocate(",
                "dispatch": 'backend_work("kernel dispatch",',
                "releasePlan": "drop(plan);",
                "sync": 'backend_work("sync",',
                "read": 'backend_work("readback",',
                "return": "Ok(VulkanResult {",
            },
        ),
    ):
        order = _order(squash(body), {k: re.escape(squash(v)) for k, v in sites.items()})
        rows.append(f"def {name}Path : List String := {json.dumps(order)}")
    return "\n".join(rows) + "\n"


def _widths() -> str:
    metal = _rust(host.ROOT, SIM + "metal/resource.rs", ("required_address_type",))
    cuda = _rust(host.ROOT, SIM + "runtime/cuda/kernels.rs", ("required_address_type",))
    lanes = _rust(host.ROOT, host.STATE, ("from_u64",))
    (bits,) = re.findall(r"high: \(value >> (\d+)\) as u32,", lanes)
    for body, condition in (
        (metal, "array_len > u32::MAX as usize || lanes.iter().any(|lane| lane.high != 0)"),
        (cuda, "len > u32::MAX as usize || indices.iter().any(|index| *index > u32::MAX as usize)"),
    ):
        expected = "if " + condition + " { AddressType::U64 } else { AddressType::U32 }"
        if squash(body.split("{", 1)[1][:-1]) != squash(expected):
            raise ValueError("changed address selection")
    return f"""
def metalWide (len : Nat) (xs : List Nat) :=
  decide (len > 2^32 - 1) || xs.any (fun i => decide (i / 2^{bits} % 2^32 ≠ 0))
def cudaWide (len : Nat) (xs : List Nat) :=
  decide (len > 2^32 - 1) || xs.any (fun i => decide (i > 2^32 - 1))
"""


def _reduction(groups: str, plan: str) -> str:
    """Lower the two adjacent live pairs, preserving the checked sums and tuple selectors."""
    # Match an entire arm sequence. @ is a Rust operand, % is a tuple index.
    arms = """
        DeviceAllocationMember::Contribution(bytes) => {
            contribution = contribution.checked_add(bytes).ok_or(CoreError::ResourceSizeOverflow {
                operation: "device contribution lifetime sum",
            })?
        }
        DeviceAllocationMember::PartialCurrent(bytes) => {
            current = Some(bytes);
            reduction_peak = (
                @.checked_add(@).ok_or(CoreError::ResourceSizeOverflow {
                    operation: "reduction contribution/current lifetime sum",
                })?,
                @.max(@),
            );
        }
        DeviceAllocationMember::PartialNext(bytes) => {
            let prior = current.unwrap_or(0);
            let sum = @.checked_add(@).ok_or(CoreError::ResourceSizeOverflow {
                operation: "reduction partial lifetime sum",
            })?;
            reduction_peak.0 = reduction_peak.%.max(sum);
            reduction_peak.1 = reduction_peak.%.max(@.max(@));
            current = Some(bytes);
        }
    """
    pattern = re.escape(squash(arms)).replace("@", r"(\w+)").replace("%", r"([01])")
    ((a, b, c, d, e, f, total, largest, g, h),) = re.findall(pattern, squash(groups))
    current = {"contribution": "x", "bytes": "y"}
    following = {"prior": "y", "bytes": "z"}
    code = squash(plan)
    stages = {
        "groups": "device_lifetime_groups(&device_allocations)?",
        "reduction": "let reduction_phase =",
        "host": "readback_host_lifetime(",
        "transfer": "let readback_phase =",
        "peak": "let temporary_peak =",
        "execution": "ResourceEstimate::for_statevector_with_lifetime_summaries(",
    }
    if _order(code, {k: re.escape(squash(v)) for k, v in stages.items()}) != list(stages):
        raise ValueError("changed lifetime overflow order")
    (phase,) = re.findall(
        r"letreduction_phase=device_state\.checked_add\(output\)"
        r"\.and_then\(\|sum\|sum\.checked_add\(reduction_peak\.([01])\)\)"
        r'\.ok_or\(CoreError::ResourceSizeOverflow\{operation:"devicereductionlifetimesum",\}\)\?;',
        code,
    )
    (single,) = re.findall(
        r"lettemporary_largest=device_allocations\.iter\(\)\.map\(\|member\|member\.bytes\(\)\)"
        r"\.fold\(host_output_largest,usize::max\)\.max\(reduction_peak\.([01])\)",
        code,
    )
    return f"""
def sourceCurrent (x y : Nat) := ({current[a]} + {current[b]}, max {current[c]} {current[d]})
def sourceNext (y z : Nat) := {following[e]} + {following[f]}
def sourceGroups (x y z : Nat) :=
  let first := sourceCurrent x y
  let combined := max first.{int(total) + 1} (sourceNext y z)
  (combined, max {"combined" if largest == "0" else "first.2"} (max {following[g]} {following[h]}))
def sourceReduction (state output : Nat) (peak : Prod Nat Nat) :=
  state + output + peak.{int(phase) + 1}
def sourceLargest (other : Nat) (peak : Prod Nat Nat) := max other peak.{int(single) + 1}
"""


def _cpu_buffers(plan: str) -> str:
    gate = squash(_rust(host.ROOT, host.PLAN, ("gate_scratch",)))
    pauli = squash(_rust(host.ROOT, host.PLAN, ("new_cpu_pauli",)))
    (diagonal,) = re.findall(
        r"letdiagonal=selectors\.checked_add\(phase\)\.and_then\(\|n\|n\.checked_add\(phase\)\)"
        r"\.and_then\(\|n\|n\.checked_mul\((\d+)\)\)\.ok_or\(OVERFLOW\)\?;",
        gate,
    )
    ((planes, lanes),) = re.findall(
        r"unitary=matrix\.checked_mul\((\d+)\)"
        r"\.and_then\(\|n\|n\.checked_add\(mask\.checked_mul\((\d+)\)\?\)\)"
        r"\.and_then\(\|n\|n\.checked_add\(pair\)\)\.ok_or\(OVERFLOW\)\?;",
        gate,
    )
    ((first, second),) = re.findall(
        r"plan_host\.checked_add\(host_output\)\.and_then\(\|sum\|sum\.checked_add\((\w+)\)\)"
        r"\.and_then\(\|sum\|sum\.checked_add\((\w+)\)\)\.ok_or\(CoreError::ResourceSizeOverflow",
        squash(plan),
    )
    addends = {"resident": "pair", "cpu_scratch": "scratch", "host_output": "output"}
    for body, fragment in (
        (gate, "max_run.checked_mul(7*size_of::<u32>())"),
        (gate, "max_run.checked_mul(4*scalar)"),
        (gate, "largest_unitary(circuit,3)"),
        (gate, "total_bytes:diagonal.max(unitary)"),
        (pauli, "terms.checked_mul(size_of::<[u32;5]>())"),
        (pauli, "(!scalar).then_some(DeviceAllocationMember::Output(output))"),
        (pauli, "output.checked_add(masks).and_then(|n|n.checked_add(ifscalar{0}else{masks}))"),
        (
            squash(plan),
            "ifcircuit.gates().is_empty()&&cpu_reduction.total_bytes==0{0}else{"
            "ResourceEstimate::for_statevector(circuit.n_qubits(),options.precision)?.persistent_bytes()}",
        ),
        (
            squash(plan),
            "letcpu_scratch=host.cpu_gate_scratch.total_bytes.max(cpu_reduction.total_bytes);",
        ),
        (
            squash(plan),
            ".max(host.cpu_gate_scratch.largest_bytes).max(cpu_reduction.largest_bytes)",
        ),
    ):
        if body.count(fragment) != 1:
            raise ValueError(f"changed CPU allocation operand: {fragment}")
    return f"""
def sourceCpuDiagonal (selectors phase : Nat) := (selectors + phase + phase) * {diagonal}
def sourceCpuUnitary (matrix mask pair : Nat) := matrix * {planes} + mask * {lanes} + pair
def sourceCpuRun (plan output pair diagonal unitary reduction : Nat) :=
  let scratch := max (max diagonal unitary) reduction
  plan + output + {addends[first]} + {addends[second]}
"""


def _trajectory_buffers(trajectory: str) -> str:
    code = squash(trajectory)
    (states,) = re.findall(
        r"state_bytes\.checked_mul\((\d+)\)"
        r"\.and_then\(\|bytes\|bytes\.checked_add\(probability_bytes\)\)"
        r"\.and_then\(\|bytes\|bytes\.checked_add\(workspace\)\)",
        code,
    )
    (planes,) = re.findall(
        r"letoperators=plane\.checked_mul\((\d+)\)"
        r"\.and_then\(\|bytes\|bytes\.checked_add\(size_of::<PreparedOperator>\(\)\)\)"
        r"\.and_then\(\|bytes\|bytes\.checked_mul\(channel\.operators\(\)\.len\(\)\)\)",
        code,
    )
    (last,) = re.findall(
        r"letexecution=resident\.checked_add\(result_bytes\)"
        r"\.and_then\(\|bytes\|bytes\.checked_add\(([\w.]+)\)\)",
        code,
    )
    for fragment in (
        "letworkspace=cpu_workspace_bytes(&request,result_bytes)?;",
        "checked_bytes::<(&StochasticApplication<'_>,PreparedChannel)>(request.applications.len(),",
        "forapplicationinrequest.applications{letchannel=application.channel();",
        "checked_bytes::<u32>(channel.targets().len(),",
        "resident=resident.checked_add(operators).and_then(|bytes|bytes.checked_add(targets))",
        "preparation=preparation.max(resident.checked_add(plane.max(targets)).ok_or(OVERFLOW)?);",
        "cpu_gate_scratch(request.circuit,&super::PlanBackend::CpuDirect,precision)?;",
        "Ok(preparation.max(execution))",
    ):
        if code.count(fragment) != 1:
            raise ValueError(f"changed trajectory allocation operand: {fragment}")
    operand = {"gate.total_bytes": "gate", "result_bytes": "results"}[last]
    return f"""
def sourceChannel (prior plane desc count targets : Nat) :=
  prior + (plane * {planes} + desc) * count + targets
def sourceTrajectory (state weights staged resident results gate : Nat) :=
  state * {states} + weights + max staged (resident + results + {operand})
"""


def _project(plan: str, vulkan: str, request: str, cuda: str, groups: str, trajectory: str) -> str:
    common = host._projection(
        _rust(host.ROOT, host.CIRCUIT, ("try_snapshot_parts",)),
        _rust(host.ROOT, host.CIRCUIT, ("host_plan",)),
        plan,
    )
    (chain,) = re.findall(r"let temporary_peak = (.*?);", plan, re.S)
    names = {
        "gate_phase": "g",
        "reduction_phase": "r",
        "readback_phase": "b",
        "cpu_output_phase": "c",
    }
    if not re.fullmatch(r"\w+(?:\s*\.max\(\w+\))*", chain):
        raise ValueError("unsupported temporary peak expression")
    first, *rest = (names[n] for n in re.findall(r"\b(\w+_phase)\b", chain))
    peak = first
    for term in rest:
        peak = f"(max {peak} {term})"
    sizes = re.findall(r"let \w+ = allocate\((\w+), ", vulkan)
    operands = {"bytes": "plane", "4": "4"}
    buffers = ", ".join(operands[s] for s in sizes)
    members = re.findall(r"DeviceAllocationMember::(\w+)\((\w+)\)", request)
    retained = ", ".join(operands[n] for role, n in members if role == "Output")
    ((factor, scalar),) = re.findall(
        r"let raw_bytes = bytes.checked_mul\((\d+)\).and_then\(\|n\| n.checked_add\((\d+)\)\)",
        request,
    )
    return (
        "import Std\nimport GpuShotPublication\n"
        + common
        + (host.HERE / "HostSnapshot.lean").read_text()
        + f"\ndef sourcePeak (g r b c : Nat) := {peak}\n"
        + _reduction(groups, plan)
        + _cpu_buffers(plan)
        + _trajectory_buffers(trajectory)
        + f"def sourceBuffers (plane : Nat) := [{buffers}]\n"
        + f"def sourceRetained (plane : Nat) : List Nat := [{retained}]\n"
        + f"def sourceRaw (plane : Nat) := plane * {factor} + {scalar}\n"
        + check_materialization(host.ROOT)
        + lower(
            (host.ROOT / "crates/qulomb-python/src/statevector.rs").read_text(),
            (host.ROOT / "python/qulomb/statevector.py").read_text(),
        )
        + "\n"
        + check_publication(host.ROOT)
        + _checkpoints(cuda, vulkan)
        + _targets(cuda)
        + _widths()
        + (HERE / "Resources.lean").read_text()
    )


def _check_vulkan(out: Path, body: str) -> None:
    source = (host.ROOT / SIM / "vulkan.rs").read_text()
    state = (host.ROOT / host.STATE).read_text()
    helpers = [
        source[source.index("const WORKGROUP:") : source.index("#[cfg(test)]")],
        source[
            source.index("pub(crate) struct VulkanResult") : source.index(
                "pub(crate) struct VulkanContext"
            )
        ],
        state[state.index("pub struct StateVector {") : state.index("impl StateVector {")],
        "impl StateVector {" + extract(state, "parts") + extract(state, "parts_mut") + "}",
        extract(state, "try_reserve_vec"),
        *(
            extract(source, fn)
            for fn in ("allocate", "backend_work", "checked_bytes", "decode", "dimensions")
        ),
    ]
    template = host._once((HERE / "vulkan_probe.rs.in").read_text(), "@HOST@", "\n".join(helpers))
    tail = body[body.index("let StateVectorParts::F32") :]
    dispatch = "})?;\n        drop(plan);"
    for name, code, expected in (
        ("vulkan_probe", tail, ""),
        (
            "ignored_dispatch",
            host._once(tail, dispatch, "}).ok();\n        drop(plan);"),
            "continued after failure at 5",
        ),
        (
            "wrong_imag",
            host._once(tail, "state_im.copy_from_slice(im)", "state_im.copy_from_slice(re)"),
            "wrong imaginary plane",
        ),
    ):
        binary = _compile(host._once(template, "@EXECUTE@", code), out / name, ())
        result = subprocess.run([binary], text=True, capture_output=True)
        (out / f"{name}.log").write_text(result.stderr)
        if bool(result.returncode) != bool(expected) or expected not in result.stderr:
            raise ValueError(f"{name}: unexpected Vulkan result: {result.stderr}")
        print(f"{name}: {'rejected' if expected else 'passed'}")


def _prove(out: Path, name: str, source: str, failure: str = "") -> None:
    path = out / f"{name}.lean"
    path.write_text(source)
    result = subprocess.run(
        ["lean", "-DwarningAsError=true", str(path)], capture_output=True, text=True
    )
    log = result.stdout + result.stderr
    (out / f"{name}.log").write_text(log)
    if failure:
        if not result.returncode or not any(
            f"'DeviceResources.{failure}'" in line and "sorryAx" in line
            for line in result.stdout.splitlines()
        ):
            raise ValueError(f"{name}: expected theorem failure, see {out}")
    elif result.returncode or "sorryAx" in log:
        raise ValueError(f"resource proof failed, see {out}")
    print(f"{name}: {'rejected' if failure else 'proved'}")


def _check(out: Path) -> None:
    host._check_host_plan()
    prepared._check_sources()
    cuda = _rust(host.ROOT, prepared.CUDA_EXEC, ("execute_to_device",))
    plan = _rust(host.ROOT, host.PLAN, ("new_with_readback_and_output_phase_and_fusion",))
    vulkan = _rust(host.ROOT, SIM + "vulkan.rs", ("execute",))
    request = _rust(host.ROOT, SIM + "vulkan.rs", ("request_plan",))
    lifetime = _rust(host.ROOT, SIM + "resource.rs", ("readback_host_lifetime",))
    groups = _rust(host.ROOT, SIM + "resource.rs", ("device_lifetime_groups",))
    summary = _rust(host.ROOT, host.STATE, ("for_statevector_with_lifetime_summaries",))
    for body, fragment in (
        (
            groups,
            "DeviceAllocationMember::StateReal(bytes) |"
            "DeviceAllocationMember::StateImaginary(bytes)"
            "=> { state = state.checked_add(bytes).ok_or(CoreError::ResourceSizeOverflow",
        ),
        (
            groups,
            "DeviceAllocationMember::Output(bytes) => {"
            "output = output.checked_add(bytes).ok_or(CoreError::ResourceSizeOverflow",
        ),
        (
            groups,
            "let mut contribution = 0usize; let mut current = None;"
            "let mut reduction_peak = (0usize, 0usize); for member in members { match *member {",
        ),
        (
            groups,
            "if current.is_none() { reduction_peak = (contribution, contribution); }"
            "Ok((state, scratch, output, reduction_peak))",
        ),
        (
            plan,
            "let (device_state, scratch, output, reduction_peak) ="
            "device_lifetime_groups(&device_allocations)?;",
        ),
        (summary, ".max(construction.1).max(temporary_peak.1),"),
        (request, "PlanReadback::Buffer {raw_bytes, final_vec_bytes: bytes,}"),
        (vulkan, 'drop(plan); backend_work("sync",'),
        (lifetime, "raw_bytes.checked_add(final_vec_bytes).ok_or(CoreError::ResourceSizeOverflow"),
        (
            plan,
            "let readback_phase = device_state.checked_add(output)"
            ".and_then(|sum| sum.checked_add(readback_host))",
        ),
        (
            plan,
            "(0, 0), (construction_total, construction_largest),"
            " (temporary_peak, temporary_largest), )?;",
        ),
        (summary, "let execution_peak = persistent_bytes.checked_add(temporary_peak.0).ok_or("),
        (summary, "estimated_peak_bytes: construction.0.max(execution_peak),"),
    ):
        if squash(body).count(squash(fragment)) != 1:
            raise ValueError(f"changed resource operand: {fragment}")
    _check_vulkan(out, vulkan)
    trajectory = _rust(host.ROOT, SIM + "trajectory.rs", ("run_cpu", "cpu_workspace_bytes"))
    base = dict(
        groups=groups, plan=plan, vulkan=vulkan, request=request, cuda=cuda, trajectory=trajectory
    )
    _prove(out, "resources", _project(**base))
    # The reduction-only role omits an allocation from two simultaneous peaks.
    early_release = host._once(
        request,
        "Output(bytes),\n            DeviceAllocationMember::Output(4)",
        "Contribution(bytes),\n            DeviceAllocationMember::Output(4)",
    )
    page = "preflight(&plan, &self.limits, memory.max_page_size, memory.alignment)?;"
    materialize = "let mut state = plan.initial_state().materialize(len, Precision::F32)?;"
    late_page = host._once(
        host._once(vulkan, page, ""), materialize, materialize + "\n        " + page
    )
    for name, changes, failure in (
        (
            "lost_kraus_imaginary",
            {"trajectory": host._once(trajectory, "checked_mul(2)", "checked_mul(1)")},
            "cpu_channel_prefix",
        ),
        (
            "lost_trajectory_gate",
            {
                "trajectory": host._once(
                    trajectory, "checked_add(gate.total_bytes)", "checked_add(result_bytes)"
                )
            },
            "cpu_trajectory_lifetimes",
        ),
        (
            "lost_cpu_state",
            {"plan": host._once(plan, "sum.checked_add(resident)", "sum.checked_add(host_output)")},
            "cpu_lifetimes",
        ),
        (
            "single_instead_of_total",
            {
                "plan": host._once(
                    plan, "checked_add(reduction_peak.0)", "checked_add(reduction_peak.1)"
                )
            },
            "reduction_contract",
        ),
        (
            "total_instead_of_single",
            {"plan": host._once(plan, ".max(reduction_peak.1)", ".max(reduction_peak.0)")},
            "reduction_contract",
        ),
        (
            "lost_current",
            {"groups": host._once(groups, "let sum = prior", "let sum = bytes")},
            "reduction_contract",
        ),
        ("late_page", {"vulkan": late_page}, "preceding_page"),
        (
            "stale_bank",
            {
                "cuda": host._once(
                    cuda, "&[&buffers.real, &buffers.imag]", "&[&buffers.real, &buffers.real]"
                )
            },
            "same_target",
        ),
        ("early_release", {"request": early_release}, "retained_transfer"),
        (
            "lost_transfer",
            {"plan": host._once(plan, ".max(readback_phase)", ".max(gate_phase)")},
            "fits",
        ),
        (
            "lost_scalar",
            {"vulkan": host._once(vulkan, "allocate(4,", "allocate(bytes,")},
            "vulkan_requests",
        ),
    ):
        _prove(out, name, _project(**(base | changes)), failure)


if __name__ == "__main__":
    _check(Path(sys.argv[1]))
