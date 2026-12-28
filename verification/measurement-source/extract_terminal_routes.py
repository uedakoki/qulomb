"""Check the narrow reviewed QURI terminal dispatch and emit its route model."""

import ast
import hashlib
import json
import re
import symtable
import sys
from pathlib import Path

# A matched function is a reviewed interpretation, not a general Python
# translation. Native/NumPy effects are explicit parameters of the Lean model.
HASHES = {
    "sampler.py": (
        (
            "_validate_host_sample_shots",
            "6c91fd8de4d8c03e3051517095bc5da9fd8e3f7520e00d4c634b7f97400a3056",
        ),
        (
            "_sample_native_circuit",
            "fce6400041a03938aaf89ef1e98942b86b83fb1285c20841711e6746906bc2fa",
        ),
        (
            "create_vector_sampler",
            "d28ad7e6d3a1dd684a036303715055db7d724bfc3c863d64f07f9de7e6ea5be4",
        ),
        (
            "create_vector_state_sampler",
            "713ddddb0150e55e755e52ca19246d0b135d205bd7fa12bb7438bbae9de699db",
        ),
        (
            "_ideal_result_from_circuit",
            "95438b2bdb7c59254a0860d5bcea67862e523ec8c79a64541769036ff4f5ea0a",
        ),
        (
            "create_vector_ideal_sampler",
            "0a159015e41b263a03d4c6137aca486137d1d9e0699c370ec128f1123d23e0b5",
        ),
        (
            "create_vector_ideal_state_sampler",
            "c45de8b3f373f9f413a657d3be5d74ff9880efe6da09e86a47b14f1dbfd073a3",
        ),
    ),
    "_sampling_backend.py": (
        (
            "probability_vector",
            "08b6153a4cd3a3a8c8b0536ea4aec57f5ff4c2bbb9f42b069830aeaf22e6488b",
        ),
        (
            "native_sample_counts",
            "a7922705ab0bc37cad2b5025e178301b0db82feae99e183d3036c7ba895c3431",
        ),
        (
            "native_ideal_counts",
            "cbb4248ad137581f941f3368641d41267cab2f854ba031d6c60715cc27ad49cc",
        ),
        (
            "host_sample_counts",
            "75ad38b5c13fe1f6e094deccdb8891c1895885d449ab9a7b4733c2c976293ecc",
        ),
        (
            "adapt_sample_result",
            "d3778bc426f4025785df9ce049b7b7705776a2a19fcf1d46e65074707eeb48ea",
        ),
    ),
}


def _named(tree: ast.Module, name: str) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    ]


def _constant(tree: ast.Module, name: str) -> ast.expr:
    values = []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            values.append(node.value)
    if len(values) != 1:
        raise SystemExit(f"{name}: expected one module assignment")
    return values[0]


def _guard_sampling_imports(tree: ast.Module, source: str, *, extra: str = "") -> None:
    # Check the actual static bindings, not only the function bodies they use.
    # Reflective rebinding/import hooks and external module effects aren't modeled.
    required = ast.parse(
        """
from . import _sampling_backend
from ._sampling_backend import host_sample_counts as _host_sample_counts
"""
        + extra
    )
    expected = {
        node.names[0].asname or node.names[0].name: ast.dump(node)
        for node in required.body
        if isinstance(node, ast.ImportFrom)
    }
    scope = symtable.symtable(source, "sampler.py", "exec")
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal)) and set(node.names) & expected.keys():
            raise SystemExit("changed terminal sampling binding: explicit rebinding")
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for alias in node.names:
            if alias.name == "*":
                raise SystemExit("changed terminal sampling binding: wildcard import")
            name = alias.asname or alias.name.split(".")[0]
            if name in expected:
                if (
                    name in found
                    or node not in tree.body
                    or ast.dump(node) != expected[name]
                    or scope.lookup(name).is_assigned()
                ):
                    raise SystemExit(f"changed terminal sampling binding: {name}")
                found.add(name)
    if found != expected.keys():
        raise SystemExit("changed terminal sampling binding: missing expected import")


def _extract(folder: Path) -> tuple[int, str, list[str]]:
    items = {}
    for file, expected in HASHES.items():
        source = (folder / file).read_text(encoding="utf-8")
        tree = ast.parse(source)
        if file == "sampler.py":
            _guard_sampling_imports(tree, source)
        items[file] = tree
        for name, digest in expected:
            defs = _named(tree, name)
            if len(defs) != 1 or hashlib.sha256(ast.dump(defs[0]).encode()).hexdigest() != digest:
                raise SystemExit(f"{name}: changed reviewed terminal control or data flow")
    s = items["sampler.py"]
    # The native width is derived from the authoritative NumPy dtype; no claim
    # about multinomial's stochastic semantics is made here.
    native = ast.unparse(_constant(s, "_MAX_NATIVE_SAMPLE_SHOTS"))
    host = ast.unparse(_constant(s, "_MAX_HOST_SAMPLE_SHOTS"))
    if (native, host) != ("int(np.iinfo(np.uint32).max)", "int(np.iinfo(np.int64).max)"):
        raise SystemExit("changed terminal native/host representation")
    ideal = ast.literal_eval(_constant(s, "_MAX_NATIVE_IDEAL_SHOTS").left)
    right = ast.literal_eval(_constant(s, "_MAX_NATIVE_IDEAL_SHOTS").right)
    if not isinstance(_constant(s, "_MAX_NATIVE_IDEAL_SHOTS").op, ast.LShift) or not (
        0 <= right <= 63
    ):
        raise SystemExit("unsupported ideal weight policy")
    cap = ast.literal_eval(_constant(s, "NATIVE_SAMPLER_UNAVAILABLE"))
    if not isinstance(cap, str) or not cap.isascii() or not cap.isidentifier():
        raise SystemExit("unsupported terminal capability literal")
    decision = _named(s, "_sample_native_circuit")[0]
    device_case = next(
        n.value
        for n in decision.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "native_device" for t in n.targets)
    )
    devices = ast.literal_eval(device_case.comparators[0])
    return ideal << right, cap, sorted(devices)


def _guard_cpu_caller(path: Path) -> None:
    # Full named body establishes the capture/argument handoff, and makes the
    # result-after-success check fail closed on a changed caller. Only the
    # loop driver and selected-basis mutation are proved by Aeneas/Lean.
    matches = re.findall(
        r"^pub fn sample_counts_with_options_and_metrics\b.*?^\}$",
        path.read_text(encoding="utf-8"),
        re.S | re.M,
    )
    expected = "e006ebdad942d28441fb4d4de3721bf0ddd3b9db7f7aefaced32e1912154ba5e"
    if (
        len(matches) != 1
        or hashlib.sha256(" ".join(matches[0].split()).encode()).hexdigest() != expected
    ):
        raise SystemExit("changed reviewed CPU terminal caller")


if __name__ == "__main__":
    _guard_cpu_caller(Path(sys.argv[2]))

    ideal, cap, devices = _extract(Path(sys.argv[1]))
    print(
        "def nativeLimit : Nat := 2^32 - 1\n"
        "def hostLimit : Nat := 2^63 - 1\n"
        f"def idealLimit : Nat := {ideal}\n"
        f"def exactNativeUnavailable : String := {json.dumps(cap)}\n"
        f"def sourceNativeDevices : List String := {json.dumps(devices)}\n"
    )
