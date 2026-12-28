"""Project the actual ordered GPU shot publication and public error discriminators."""

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

from lower_shot_schedule import CORE, CUDA, METAL, SHOTS, _function


def _one(source: str, pattern: str) -> re.Match[str]:
    (match,) = list(re.finditer(pattern, source, re.M))
    return match


def _order(source: str, checks: dict[str, str]) -> list[str]:
    return sorted(checks, key=lambda phase: _one(source, checks[phase]).start())


def _readiness(root: Path) -> tuple[list[str], list[str], bool]:
    run = _function(root, SHOTS, "run")
    _one(
        run,
        r"while start < shots \{[\s\S]+?execute_batch\([\s\S]+?\)\?;\s*"
        r"let partial = backend\.finish\(&buffers\.state, &buffers\.status, "
        r"&buffers\.classical, count\)\?;\s*merge_counts\(&mut counts, partial\)\?;\s*"
        r"start \+= count;\s*}\s*Ok\(counts\)",
    )
    batch = _function(root, SHOTS, "execute_batch")
    metal = batch + "\n" + _function(root, METAL / "sampling.rs", "finish")
    finish = _function(root, CUDA / "execution.rs", "finish")
    decode = _function(root, CUDA / "execution.rs", "decode_cuda_shot_counts")
    _one(finish, r"decode_cuda_shot_counts\(\s*&words,\s*self\.layout\.classical_words,")
    _one(decode, r"for words in words\.chunks_exact\(classical_words\) \{")
    cuda = batch + "\n" + finish + "\n" + decode
    decoder = _function(root, METAL / "readback.rs", "decode_shot_metadata")
    _one(
        decoder,
        r"if metadata\[0\] != 0 \{[\s\S]*?"
        r"return Err\(CoreError::BackendExecutionFailed\(message\.to_owned\(\)\)\);",
    )
    status_error = _function(root, CUDA / "execution.rs", "cuda_measurement_status_error")
    _one(status_error, r"CoreError::BackendExecutionFailed\(message\.to_owned\(\)\)")
    gates = r"^    for gate in gates \{"
    metal_steps = _order(
        metal,
        {
            "gates": gates,
            "aggregate": r"^        launch_sparse_aggregation\(\n(?:[^\n]+\n)+?        \)\?;",
            "fence": r"sync_client\(client, &\[&metadata, &rows, &state\.real, &state\.imag\]\)\?;",
            "metadata": r"let metadata_bytes = read_buffer\(client, metadata\)\?;",
            "metadataShape": r"let metadata_values = checked_readback::<u32>\("
            r'&metadata_bytes, 4, "shot metadata"\)\?;',
            "status": r"let row_count = decode_shot_metadata\(metadata_values, shots\)\?;",
            "prefix": r"let readback = checked_shot_readback_layout\("
            r"row_count, self\.row_words, row_bytes\)\?;",
            "rowsRead": r"let raw = read_buffer\(\s*client,\s*"
            r"rows\.offset_end\(u64::try_from\(readback\.trim_bytes\)[\s\S]*?^        \)\?;",
            "rowsShape": r"let values =\s*checked_readback::<u32>\("
            r'&raw, readback\.prefix_elements, "shot aggregation rows"\)\?;',
            "decode": r"let counts = decode_sparse_shot_counts\(\n(?:[^\n]+\n)+?        \)\?;",
        },
    )
    _one(metal, r"decode_sparse_shot_counts\([\s\S]*?^        \)\?;[\s\S]*?Ok\(counts\)")
    cuda_steps = _order(
        cuda,
        {
            "initialize": r"^    launch_initialize_shots\([\s\S]*?^    \)\?;",
            "gates": gates,
            "fence": r"sync_client\(self\.context, &\[status, classical, "
            r"&state\.real, &state\.imag\]\)\?;",
            "statusRead": r"let statuses = read_u32_buffer\("
            r'self\.context, status, shots, "CUDA shot status"\)\?;',
            "status": r"if let Some\(status_value\) = statuses\.into_iter\(\)"
            r"\.find\(\|&status\| status != 0\) \{\s*"
            r"return Err\(cuda_measurement_status_error\(status_value\)\);",
            "rowsRead": r"let words = read_u32_buffer\(\s*self\.context,\s*classical,\s*"
            r'word_count,\s*"CUDA shot classical register",\s*\)\?;',
            "key": r"let mut key = try_reserve_vec::<u64>\(classical_limbs\)\?;",
            "insert": r"if let Some\(\(_, count\)\) = counts\.iter_mut\(\)\.find\("
            r"\|\(observed, _\)\| observed == &key\) \{",
        },
    )
    aggregator = _function(root, CORE / "kernels/sampler.rs", "aggregate_sparse_counts_kernel")
    latch = _one(
        aggregator,
        r"if (failed == 0u32 && )?status\[shot\] != 0u32 \{\s*failed = status\[shot\];\s*}",
    )[1]
    _one(aggregator, r"let mut failed = 0u32;\s*let mut shot = 0usize;\s*while shot < shots \{")
    _one(aggregator, r"shot = shot \+ 1usize;\s*}\s*metadata\[0\] = failed;")
    return metal_steps, cuda_steps, latch is not None


def _public(root: Path) -> str:
    core = (root / CORE / "error.rs").read_text()
    py = root / "python/qulomb"
    categories = next(
        ast.literal_eval(node.value)
        for node in ast.parse((py / "errors.py").read_text()).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(name, ast.Name) and name.id == "_ERROR_CATEGORIES" for name in node.targets
        )
    )
    # Reuse the full Rust/PyO3 and Python bindings checked by check_cpu_shot_abi
    # after elaboration. These operand checks expose only the relevant public view.
    bridge = (root / "crates/qulomb-python/src/error.rs").read_text()
    transfer = _one(
        bridge, r"let \(requested_bytes, limit_bytes\) = match &err \{([\s\S]*?)\n    };"
    )[1]
    translator = (py / "_error_translation.py").read_text()
    _one(
        translator,
        r'requested_bytes = _native_resource_bytes\(exc, "requested_bytes"\)\s*'
        r'limit_bytes = _native_resource_bytes\(exc, "limit_bytes"\)\s*raise ExecutionError\('
        r"[\s\S]*?requested_bytes=requested_bytes,\s*limit_bytes=limit_bytes,",
    )
    rows = []
    for variant in ("BackendExecutionFailed", "ResourceAllocationFailed", "ResourceLimitExceeded"):
        code = _one(core, rf'Self::{variant} => "(\w+)",')[1]
        metadata = {
            "BackendExecutionFailed": r"_ => \(None, None\)",
            "ResourceAllocationFailed": r"CoreError::ResourceAllocationFailed \{\s*"
            r"requested_bytes, \.\.,?\s*\}"
            r" => \(Some\(\*requested_bytes\), None\)",
            "ResourceLimitExceeded": r"CoreError::ResourceLimitExceeded \{\s*"
            r"requested_bytes,\s*limit_bytes,\s*\}"
            r" => \(Some\(\*requested_bytes\), Some\(\*limit_bytes\)\)",
        }
        _one(transfer, metadata[variant])
        rows.append(f"({json.dumps(code)}, {json.dumps(categories[code])})")
    return "[" + ", ".join(rows) + "]"


def _metal_source(root: Path) -> None:
    # The wide gate already binds the complete CUDA executor in
    # raw-gpu-geometry. Reuse the existing whole Metal producer receipt so
    # an active replacement cannot hide behind a cfg-disabled named decoy.
    path = METAL / "sampling.rs"
    seal = root / "verification/compact-boundary/producer.sha256"
    (expected,) = [
        digest
        for digest, file, name in (line.split() for line in seal.read_text().splitlines())
        if (file, name) == (path.as_posix(), "*")
    ]
    if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
        raise ValueError("changed active Metal shot producer")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2:] == ["--check-metal-source"]:
        _metal_source(root)
        raise SystemExit
    if len(sys.argv) != 2:
        raise SystemExit("usage: lower_gpu_shot_publication.py ROOT [--check-metal-source]")
    metal, cuda, latch = _readiness(root)
    print("namespace ActualGpuShotPublication")
    print(f"def metalStages : List String := {json.dumps(metal)}")
    print(f"def cudaStages : List String := {json.dumps(cuda)}")
    print(f"def latchFirst : Bool := {str(latch).lower()}")
    print(f"def publicCodes : List (Prod String String) := {_public(root)}")
    print("end ActualGpuShotPublication")
