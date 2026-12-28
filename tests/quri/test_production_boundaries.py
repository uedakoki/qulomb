"""Static contracts for the QURI adapter's production dependency boundary."""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest
import qulomb

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_ADAPTER_ROOT = _REPOSITORY_ROOT / "python" / "qulomb_quri"

# These calls are the complete, deliberately private bridge approved for the
# adapter.  The key includes the owning module so a new caller cannot silently
# widen the boundary by reusing an already-approved method name.
_APPROVED_PRIVATE_BRIDGE_CALLS = Counter(
    {
        ("_estimator_batch.py", "_estimate_batch"): 1,
        ("convert.py", "_gate_records"): 1,
        ("_estimator_execution.py", "_general_pauli_expectations"): 1,
        ("_estimator_execution.py", "_multi_term_z_expectations"): 1,
        ("_estimator_execution.py", "_prepare_state"): 3,
        ("_estimator_execution.py", "_probabilities"): 2,
        ("_estimator_execution.py", "_single_term_z_expectation"): 2,
        ("_sampling_backend.py", "_ideal_counts"): 2,
        ("_sampling_backend.py", "_probabilities"): 2,
        ("_sampling_backend.py", "_sample_compact_counts"): 2,
        ("sampler.py", "_run_trajectory"): 1,
        ("convert.py", "_multi_controlled"): 1,
        ("parametric.py", "_compile_rotations"): 1,
        ("density.py", "_preflight_density_matrix"): 1,
        ("density.py", "_run_density_matrix"): 1,
        ("estimator.py", "_prepare_state"): 2,
        ("estimator.py", "_prepare_overlap_bra"): 1,
        ("estimator.py", "_inner_product"): 1,
        # Independent, re-entry-checked host copy for public state evaluation only.
        ("state.py", "_to_reusable_numpy"): 1,
    }
)


def _production_modules() -> list[Path]:
    return sorted(_ADAPTER_ROOT.glob("*.py"))


def _private_bridge_usage(
    tree: ast.AST,
    *,
    module_name: str,
) -> tuple[Counter[tuple[str, str]], list[str]]:
    direct_attributes = {
        id(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    calls: Counter[tuple[str, str]] = Counter()
    indirect: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            attribute = node.attr
            if not attribute.startswith("_") or attribute.startswith("__"):
                continue
            receiver = ast.unparse(node.value)
            if receiver in {"self", "_execution"}:
                continue
            if id(node) in direct_attributes:
                calls[(module_name, attribute)] += 1
            else:
                indirect.append(f"{module_name}:{node.lineno}: indirect .{attribute} load")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and node.args[1].value.startswith("_")
            and not node.args[1].value.startswith("__")
            and ast.unparse(node.args[0]) not in {"self", "_execution"}
        ):
            indirect.append(f"{module_name}:{node.lineno}: indirect getattr {node.args[1].value}")
    return calls, indirect


def test_quri_production_imports_qulomb_only_from_the_public_root() -> None:
    violations: list[str] = []
    root_imports: set[str] = set()
    for path in _production_modules():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module is not None:
                if node.module.startswith("qulomb."):
                    violations.append(f"{path.name}:{node.lineno}: from {node.module}")
                elif node.module == "qulomb":
                    root_imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("qulomb."):
                        violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
    assert violations == []
    assert root_imports <= set(qulomb.__all__)


def test_private_qulomb_bridge_calls_match_the_exact_allowlist() -> None:
    actual: Counter[tuple[str, str]] = Counter()
    indirect: list[str] = []
    for path in _production_modules():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        module_calls, module_indirect = _private_bridge_usage(tree, module_name=path.name)
        actual.update(module_calls)
        indirect.extend(module_indirect)
    assert indirect == []
    assert actual == _APPROVED_PRIVATE_BRIDGE_CALLS


@pytest.mark.parametrize(
    "source",
    [
        "simulator = Simulator(device='cpu')\ncall = simulator._prepare_state\ncall(circuit)\n",
        "simulator = Simulator(device='cpu')\ngetattr(simulator, '_prepare_state')(circuit)\n",
    ],
    ids=["attribute-alias", "constant-getattr"],
)
def test_private_bridge_audit_rejects_indirect_access(source: str) -> None:
    tree = ast.parse(source, filename="synthetic.py")
    calls, indirect = _private_bridge_usage(tree, module_name="synthetic.py")
    assert calls == Counter()
    assert len(indirect) == 1


def test_only_estimator_retains_a_private_prepared_owner() -> None:
    estimator_source = (_ADAPTER_ROOT / "estimator.py").read_text(encoding="utf-8")
    assert '"_cached_prepared"' in estimator_source
    assert "prepared.close()" in estimator_source

    for module_name in ("sampler.py", "_sampling_backend.py"):
        source = (_ADAPTER_ROOT / module_name).read_text(encoding="utf-8")
        assert "_cached_prepared" not in source
        assert "_prepare_state" not in source


def test_host_sampling_rng_protocol_declares_only_multinomial() -> None:
    tree = ast.parse((_ADAPTER_ROOT / "_sampling_backend.py").read_text(encoding="utf-8"))
    protocol = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_RandomGenerator"
    )
    assert {node.name for node in protocol.body if isinstance(node, ast.FunctionDef)} == {
        "multinomial"
    }
