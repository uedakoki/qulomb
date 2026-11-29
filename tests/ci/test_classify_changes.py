from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
from dataclasses import dataclass
from importlib import util
from pathlib import Path
from types import ModuleType

import pytest

CLASSIFIER = Path(__file__).parents[2] / "scripts" / "ci" / "classify_changes.py"
QUALITY_WORKFLOW = Path(__file__).parents[2] / ".github" / "workflows" / "quality.yml"
PERIODIC_WORKFLOW = Path(__file__).parents[2] / ".github" / "workflows" / "periodic.yml"

CHECKOUT_ACTION = "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1"
INSTALL_NIX_ACTION = "cachix/install-nix-action@448cde739abec1eaf0646249e3d25bb8d9bc7702"
MAGIC_NIX_CACHE_ACTION = (
    "DeterminateSystems/magic-nix-cache-action@84c0677f58dcedf3b91f8223ce36a9ea5b3c84b7"
)
CACHE_ACTION = "actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9"
CACHE_RESTORE_ACTION = "actions/cache/restore@55cc8345863c7cc4c66a329aec7e433d2d1c52a9"
CACHE_SAVE_ACTION = "actions/cache/save@55cc8345863c7cc4c66a329aec7e433d2d1c52a9"


def _action_steps_by_job(workflow: str) -> dict[str, list[tuple[str, bool]]]:
    jobs = workflow.split("jobs:\n", maxsplit=1)[1]
    action_steps: dict[str, list[tuple[str, bool]]] = {}
    current_job: str | None = None
    current_action_index: int | None = None

    for line in jobs.splitlines():
        if match := re.fullmatch(r"  ([a-z][a-z0-9_-]*):", line):
            current_job = match.group(1)
            action_steps[current_job] = []
            current_action_index = None
            continue

        if current_job is None:
            continue
        if match := re.fullmatch(r"      - uses: (\S+) # \S+", line):
            action_steps[current_job].append((match.group(1), False))
            current_action_index = len(action_steps[current_job]) - 1
            continue
        if line.startswith("      - "):
            current_action_index = None
            continue
        if line == "          use-flakehub: false" and current_action_index is not None:
            action, _ = action_steps[current_job][current_action_index]
            action_steps[current_job][current_action_index] = (action, True)

    return action_steps


@dataclass
class GitRepo:
    path: Path

    def git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=self.path,
            check=True,
            capture_output=True,
            text=True,
        )

    def commit(self, changes: dict[str, str | None], message: str = "test change") -> str:
        for relative_path, content in changes.items():
            path = self.path / relative_path
            if content is None:
                path.unlink()
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        self.git("add", "--all")
        self.git("commit", "--quiet", "--message", message)
        return self.git("rev-parse", "HEAD").stdout.strip()

    def rename(self, old: str, new: str) -> str:
        destination = self.path / new
        destination.parent.mkdir(parents=True, exist_ok=True)
        (self.path / old).rename(destination)
        return self.commit({})

    def add_symlink(self, path: str, target: str) -> str:
        link = self.path / path
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)
        return self.commit({})

    def change_mode(self, path: str, mode: int) -> str:
        os.chmod(self.path / path, mode)
        return self.commit({})

    def add_gitlink(self, path: str, target: str) -> str:
        self.git("update-index", "--add", "--cacheinfo", f"160000,{target},{path}")
        self.git("commit", "--quiet", "--message", "add gitlink")
        return self.git("rev-parse", "HEAD").stdout.strip()

    def classify(
        self, base: str, head: str, *, force_full: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        command = [
            sys.executable,
            str(CLASSIFIER),
            "--base",
            base,
            "--head",
            head,
        ]
        if force_full is not None:
            command.extend(["--force-full", force_full])
        return subprocess.run(command, cwd=self.path, capture_output=True, text=True)


@pytest.fixture
def git_repo(tmp_path: Path) -> GitRepo:
    repo = GitRepo(tmp_path)
    repo.git("init", "--quiet")
    repo.git("config", "user.email", "ci@example.com")
    repo.git("config", "user.name", "CI Test")
    repo.git("config", "core.filemode", "true")
    return repo


def output(result: subprocess.CompletedProcess[str]) -> dict[str, object]:
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_quality_workflow_gate_semantics_are_explicit() -> None:
    workflow = QUALITY_WORKFLOW.read_text()

    assert (
        """on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
    types: [opened, synchronize, reopened, ready_for_review]
  workflow_dispatch:
"""
        in workflow
    )
    triggers = workflow.split("\nconcurrency:\n", maxsplit=1)[0]
    assert "  workflow_dispatch:\n" in triggers
    assert "inputs:" not in triggers
    assert "metal_cache_mode" not in workflow

    for fragment in (
        "jobs:\n  classify:",
        "      metal_required: ${{ steps.publish.outputs.metal_required }}",
        "      metal_reason: ${{ steps.publish.outputs.metal_reason }}",
        "      docs_examples_required: ${{ steps.publish.outputs.docs_examples_required }}",
        'metal_required = result.get("metal_required", True)',
        'metal_reason = result.get("metal_reason", "classifier did not publish a Metal decision")',
        'workflow_lint_required = result.get("workflow_lint_required", True)',
        'quri_forward_required = result.get("quri_forward_required", True)',
        "  python:\n    needs: classify",
        "  docs:\n    needs: classify",
        "  rust:\n    needs: classify",
        "  workflow_lint:\n    needs: classify",
        "  msrv:\n    needs: classify",
        "  quri_matrix:\n    needs: classify",
        "  ecosystem_audit_rust:\n    needs: classify",
        "  ecosystem_audit_python:\n    needs: classify",
        "  latest_rust:\n    needs: classify",
        (
            "  quality:\n    needs: [classify, docs, python, rust, workflow_lint, msrv, "
            "quri_matrix, ecosystem_audit_rust, ecosystem_audit_python, latest_rust, metal]"
        ),
        (
            "            pull_request)\n"
            '              base="$PR_BASE_SHA"\n'
            '              head="$HEAD_SHA"'
        ),
        '            workflow_dispatch)\n              head="$HEAD_SHA"',
        '              force_full=(--force-full "workflow_dispatch always runs the full gate")',
        "nix develop --command just check-python",
        "nix develop --command just check-docs",
        "nix develop --command just check-rust",
        "nix develop --command just lint-workflows",
        "nix develop --command just test-msrv",
        "nix develop --command just dependency-matrix",
        "nix develop --command uv python install --no-bin 3.14",
        "nix develop --command uv python find --no-project --managed-python 3.14",
        'nix develop --command just dependency-matrix --forward-python "$forward_python"',
        "nix develop --command just audit-dependencies rust",
        "nix develop --command just audit-dependencies python",
    ):
        assert fragment in workflow

    metal = workflow.split("\n  metal:\n", maxsplit=1)[1]
    assert "needs: classify" in metal
    targeted_push = (
        "if: ${{ !github.event.repository.private && (github.event_name == 'workflow_dispatch' || "
        "(github.event_name == 'push' && github.ref == 'refs/heads/main' && "
        "needs.classify.outputs.metal_required == 'true')) }}"
    )
    assert targeted_push in metal
    assert CACHE_ACTION not in metal
    test_metal = "nix develop --command just test-metal"
    assert metal.count(test_metal) == 1
    large_state_command = (
        "nix develop --command uv run --locked --no-sync cargo test -p qulomb-core "
        "--features metal --test metal_simulator "
        "metal_native_sample_counts_do_not_reject_statevectors_over_retired_state_size_cap "
        "-- --ignored --exact --test-threads=1"
    )
    assert large_state_command in metal
    steps = metal.split("\n      - ")
    test_metal_step = next(index for index, step in enumerate(steps) if test_metal in step)
    large_state_step = next(
        index for index, step in enumerate(steps) if large_state_command in step
    )
    assert large_state_step == test_metal_step + 1
    assert "--reinstall-package qulomb" not in metal
    assert "nix develop --command just metal-doctor" not in metal

    assert workflow.count("contents: read") == 12


def test_periodic_workflow_runs_forward_matrix_latest_rust_and_audits() -> None:
    workflow = PERIODIC_WORKFLOW.read_text()

    assert 'cron: "17 3 * * 0"' in workflow
    assert "workflow_dispatch:" in workflow
    assert "ref: ${{ github.sha }}" in workflow
    for command in (
        "just check",
        "uv python install --no-bin 3.14",
        "uv python find --no-project --managed-python 3.14",
        'just dependency-matrix --forward-python "$forward_python"',
        "set -euo pipefail",
        "just test-msrv",
        "just audit-dependencies",
        "just lint-workflows",
        "just test-msrv latest",
    ):
        assert command in workflow


def test_quality_workflow_validates_integration_revision_and_required_jobs() -> None:
    workflow = QUALITY_WORKFLOW.read_text()
    quality = workflow.split("\n  quality:\n", maxsplit=1)[1].split("\n  metal:\n", maxsplit=1)[0]

    assert "github.event.pull_request.head.sha" not in workflow
    assert workflow.count("ref: ${{ github.sha }}") == 11
    assert workflow.count("VALIDATION_TARGET_SHA: ${{ github.sha }}") == 2
    assert "always()" in quality
    assert "!github.event.repository.private" in quality

    for required_result in (
        '[[ "$CLASSIFY_RESULT" == "success" ]]',
        '[[ "$DOCS_RESULT" == "success" ]]',
        '[[ "$PYTHON_RESULT" == "success" ]]',
        '[[ "$RUST_RESULT" == "success" ]]',
        '[[ "$METAL_JOB_RESULT" == "success" ]]',
        '[[ "$METAL_STATUS" == "available" ]]',
    ):
        assert required_result in quality

    for valid_skip in (
        '[[ "$PYTHON_RESULT" == "skipped" ]]',
        '[[ "$RUST_RESULT" == "skipped" ]]',
        '[[ "$METAL_JOB_RESULT" == "skipped" ]]',
    ):
        assert valid_skip in quality

    assert "          verify_gate() {" in quality
    assert '                [[ "$result" == "success" ]] || {' in quality
    assert '                [[ "$result" == "skipped" ]] || {' in quality
    assert '                echo "Unexpected ${name}_required value: $required" >&2' in quality
    for gate in (
        "workflow_lint",
        "msrv",
        "quri_matrix",
        "ecosystem_audit_python",
        "ecosystem_audit_rust",
        "latest_rust",
    ):
        variable = gate.upper()
        assert f'verify_gate "{gate}" "${variable}_REQUIRED" "${variable}_RESULT"' in quality

    assert 'echo "Unexpected markdown_only value: $MARKDOWN_ONLY" >&2' in quality
    assert 'echo "Unexpected Metal requirement: $METAL_REQUIRED" >&2' in quality


@pytest.mark.parametrize(
    "changes",
    [
        {"docs/compatibility.md": "# After\n"},
        {"README.md": "# After\n", "python/example.py": "value = 1\n"},
    ],
    ids=["contract-markdown", "mixed-readme-and-code"],
)
def test_full_routes_run_the_live_docs_scan(git_repo: GitRepo, changes: dict[str, str]) -> None:
    base_changes = {path: "# Before\n" for path in changes if path.endswith(".md")}
    base = git_repo.commit(base_changes or {"README.md": "# Before\n"})
    head = git_repo.commit(changes)

    classified = output(git_repo.classify(base, head))
    assert classified["markdown_only"] is False

    workflow = QUALITY_WORKFLOW.read_text()
    docs = workflow.split("\n  docs:\n", maxsplit=1)[1].split("\n  python:\n", maxsplit=1)[0]
    quality = workflow.split("\n  quality:\n", maxsplit=1)[1].split("\n  metal:\n", maxsplit=1)[0]
    assert "if: ${{ needs.classify.outputs.markdown_only == 'true' }}" not in docs
    assert "run: nix develop --command just check-docs" in docs
    assert quality.count('[[ "$DOCS_RESULT" == "success" ]]') == 2


def test_quality_workflow_action_sequence_and_inputs_are_stable() -> None:
    workflow = QUALITY_WORKFLOW.read_text()
    nix_cache_sequence = [
        (CHECKOUT_ACTION, False),
        (INSTALL_NIX_ACTION, False),
        (MAGIC_NIX_CACHE_ACTION, True),
        (CACHE_ACTION, False),
    ]

    assert _action_steps_by_job(workflow) == {
        "classify": [(CHECKOUT_ACTION, False)],
        "docs": [
            (CHECKOUT_ACTION, False),
            (INSTALL_NIX_ACTION, False),
            (MAGIC_NIX_CACHE_ACTION, True),
        ],
        "python": nix_cache_sequence,
        "rust": nix_cache_sequence,
        "workflow_lint": [
            (CHECKOUT_ACTION, False),
            (INSTALL_NIX_ACTION, False),
            (MAGIC_NIX_CACHE_ACTION, True),
        ],
        "msrv": [
            (CHECKOUT_ACTION, False),
            (INSTALL_NIX_ACTION, False),
            (MAGIC_NIX_CACHE_ACTION, True),
        ],
        "quri_matrix": [
            (CHECKOUT_ACTION, False),
            (INSTALL_NIX_ACTION, False),
            (MAGIC_NIX_CACHE_ACTION, True),
        ],
        "ecosystem_audit_rust": [
            (CHECKOUT_ACTION, False),
            (INSTALL_NIX_ACTION, False),
            (MAGIC_NIX_CACHE_ACTION, True),
        ],
        "ecosystem_audit_python": [
            (CHECKOUT_ACTION, False),
            (INSTALL_NIX_ACTION, False),
            (MAGIC_NIX_CACHE_ACTION, True),
        ],
        "latest_rust": [
            (CHECKOUT_ACTION, False),
            (INSTALL_NIX_ACTION, False),
            (MAGIC_NIX_CACHE_ACTION, True),
        ],
        "quality": [
            (CHECKOUT_ACTION, False),
            ("actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9", False),
        ],
        "metal": [
            (CHECKOUT_ACTION, False),
            (INSTALL_NIX_ACTION, False),
            ("actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9", False),
        ],
    }


def test_metal_trigger_is_targeted_and_separate_from_quality() -> None:
    workflow = QUALITY_WORKFLOW.read_text()
    metal = workflow.split("\n  metal:\n", maxsplit=1)[1]

    assert "needs: classify" in metal
    assert "github.event_name == 'workflow_dispatch'" in metal
    assert "github.event_name == 'push'" in metal
    assert "github.ref == 'refs/heads/main'" in metal
    assert "needs.classify.outputs.metal_required == 'true'" in metal
    assert (
        "quality:\n    needs: [classify, docs, python, rust, workflow_lint, msrv, "
        "quri_matrix, ecosystem_audit_rust, ecosystem_audit_python, latest_rust, metal]" in workflow
    )
    assert "schedule:" not in workflow
    assert "pull_request" in workflow
    assert "concurrency:" in workflow
    assert "cancel-in-progress: true" in workflow


def test_metal_cache_layers_are_independent_and_immutable() -> None:
    workflow = QUALITY_WORKFLOW.read_text()
    metal = workflow.split("\n  metal:\n", maxsplit=1)[1]

    assert metal.count(CACHE_RESTORE_ACTION) == 3
    assert metal.count(CACHE_SAVE_ACTION) == 3
    assert metal.count("continue-on-error: true") == 6
    target_restore = metal.split("      - name: Restore target/nix cache", maxsplit=1)[1].split(
        "      - name: Restore Cargo dependency caches", maxsplit=1
    )[0]
    assert "restore-keys:" not in target_restore
    assert "metal-cargo-${{ runner.os }}-${{ runner.arch }}-" in metal
    assert "metal-uv-${{ runner.os }}-${{ runner.arch }}-" in metal
    for path in ("target/nix", "~/.cargo/registry", "~/.cargo/git", "~/.cache/uv"):
        assert path in metal
    assert "~/.cargo/registry\n            ~/.cargo/git" in metal

    target_key = next(line for line in metal.splitlines() if "METAL_TARGET_CACHE_KEY:" in line)
    assert "METAL_TARGET_CACHE_KEY: metal-target-" in target_key
    assert "${{ runner.os }}-${{ runner.arch }}-${{ github.sha }}-" not in target_key
    for target_input in (
        "hashFiles('.github/workflows/quality.yml'",
        "'flake.nix'",
        "'flake.lock'",
        "'.python-version'",
        "'.cargo/config.toml'",
        "'Cargo.toml'",
        "'Cargo.lock'",
        "'uv.lock'",
        "'crates/**/*'",
        "'pyproject.toml'",
        "'python/**/*'",
        "'justfile'",
    ):
        assert target_input in target_key
    assert "hashFiles('flake.lock', 'Cargo.lock', 'justfile'" in metal
    assert "hashFiles('flake.lock', 'uv.lock', 'justfile'" in metal
    assert "/nix/store" not in metal
    assert ".venv" not in metal
    assert "magic-nix-cache-action" not in metal
    cleanup = metal.split("name: Clean failed Metal cache restores\n", maxsplit=1)[1].split(
        "\n      - ", maxsplit=1
    )[0]
    assert "if: always()" in cleanup
    for layer in ("TARGET", "CARGO", "UV"):
        assert (
            f'if [[ "${layer}_RESTORE_OUTCOME" == failure || '
            f'"${layer}_RESTORE_OUTCOME" == cancelled ]]; then'
        ) in cleanup
    assert 'rm -rf -- "$GITHUB_WORKSPACE/target/nix"' in cleanup
    assert 'rm -rf -- "$HOME/.cargo/registry" "$HOME/.cargo/git"' in cleanup
    assert 'rm -rf -- "$HOME/.cache/uv"' in cleanup

    cache_steps = metal.split("      - ")
    for step_name, cache_key in (
        ("Restore target/nix cache", "target_key"),
        ("Restore Cargo dependency caches", "cargo_key"),
        ("Restore uv cache", "uv_key"),
        ("Save target/nix cache", "target_key"),
        ("Save Cargo dependency caches", "cargo_key"),
        ("Save uv cache", "uv_key"),
    ):
        step = next(step for step in cache_steps if f"name: {step_name}" in step)
        expected_key = f"key: ${{{{ steps.metal_cache_keys.outputs.{cache_key} }}}}"
        assert expected_key in step
        assert "hashFiles(" not in step


def test_metal_cache_modes_and_save_boundary_are_explicit() -> None:
    workflow = QUALITY_WORKFLOW.read_text()
    metal = workflow.split("\n  metal:\n", maxsplit=1)[1]
    triggers = workflow.split("\nconcurrency:\n", maxsplit=1)[0]
    assert "  workflow_dispatch:\n" in triggers
    assert "inputs:" not in triggers
    assert "metal_cache_mode" not in workflow
    assert "METAL_CACHE_MODE" not in metal
    for measurement_only_name in (
        "recovery-",
        "deps-only",
        "bypass",
        "Inject temporary",
        "branch saves",
        "env.METAL_CACHE_MODE",
        "inputs.",
    ):
        assert measurement_only_name not in metal
    assert "github.ref == 'refs/heads/main'" in metal
    assert "steps.metal_cache_save_gate.outputs.eligible == 'true'" in metal
    assert "steps.upload_metal_evidence.outcome == 'success'" in metal
    production_save = "github.event_name == 'push' && github.ref == 'refs/heads/main'"
    assert metal.count(production_save) == 4


def test_metal_cache_sequence_keeps_fail_closed_gates_adjacent() -> None:
    workflow = QUALITY_WORKFLOW.read_text()
    metal = workflow.split("\n  metal:\n", maxsplit=1)[1]
    test_metal = "nix develop --command just test-metal"
    large_state_command = (
        "nix develop --command uv run --locked --no-sync cargo test -p qulomb-core "
        "--features metal --test metal_simulator "
        "metal_native_sample_counts_do_not_reject_statevectors_over_retired_state_size_cap "
        "-- --ignored --exact --test-threads=1"
    )

    assert metal.count(test_metal) == 1
    steps = metal.split("\n      - ")
    restore_index = min(index for index, step in enumerate(steps) if CACHE_RESTORE_ACTION in step)
    cleanup_index = next(
        index for index, step in enumerate(steps) if "Clean failed Metal cache restores" in step
    )
    test_index = next(index for index, step in enumerate(steps) if test_metal in step)
    large_state_index = next(
        index for index, step in enumerate(steps) if large_state_command in step
    )
    evidence_index = next(
        index for index, step in enumerate(steps) if "Emit Metal raw evidence record" in step
    )
    summary_index = next(
        index for index, step in enumerate(steps) if "Check Metal cache save eligibility" in step
    )
    save_index = next(index for index, step in enumerate(steps) if "Save target/nix cache" in step)

    assert (
        restore_index
        < cleanup_index
        < test_index
        < large_state_index
        < evidence_index
        < summary_index
        < save_index
    )
    assert large_state_index == test_index + 1
    assert "CARGO_TARGET_DIR: ${{ github.workspace }}/target/nix" in steps[large_state_index]
    assert "--no-sync" in steps[large_state_index]
    assert "if: always()" in steps[evidence_index]
    assert "if: always()" in steps[summary_index]
    for index in (test_index, large_state_index, evidence_index, summary_index):
        assert "continue-on-error: true" not in steps[index]


def test_metal_uses_actions_timing_and_preserves_raw_phase_logs() -> None:
    workflow = QUALITY_WORKFLOW.read_text()
    metal = workflow.split("\n  metal:\n", maxsplit=1)[1]

    for custom_telemetry in (
        "started_at",
        "finished_at",
        "duration_seconds",
        "Directory bytes",
        "billable_minutes",
        "$0.062/min",
        "GITHUB_STEP_SUMMARY",
        "telemetry",
    ):
        assert custom_telemetry not in metal
    assert 'just test-metal >"$test_log" 2>&1' in metal
    assert "${{ runner.temp }}/qulomb-metal-*.log" in metal
    assert "if-no-files-found: error" in metal
    assert "retention-days: 14" in metal


@pytest.mark.parametrize("eligible", ["true", "false"])
def test_metal_cache_save_gate_fails_closed(tmp_path: Path, eligible: str) -> None:
    workflow = QUALITY_WORKFLOW.read_text()
    gate = workflow.split("name: Check Metal cache save eligibility\n", maxsplit=1)[1].split(
        "\n      - ", maxsplit=1
    )[0]
    assert (
        "ELIGIBLE: ${{ steps.metal_tests.outcome == 'success' && "
        "steps.metal_large_state.outcome == 'success' && "
        "steps.metal_record.outcome == 'success' }}"
    ) in gate
    script = gate.split("        run: |\n", maxsplit=1)[1]
    output_path = tmp_path / "github-output"
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        check=False,
        env=os.environ | {"ELIGIBLE": eligible, "GITHUB_OUTPUT": str(output_path)},
    )

    assert result.returncode == (0 if eligible == "true" else 1)
    assert output_path.read_text() == f"eligible={eligible}\n"
    if eligible == "false":
        assert "Mandatory Metal gate or evidence failed" in result.stderr


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/quality.yml",
        "Cargo.toml",
        "crates/qulomb-core/src/simulator/metal.rs",
        "crates/qulomb-python/src/lib.rs",
        "python/qulomb/_metal_diagnostics.py",
        "tests/python/test_metal_diagnostics.py",
        "tests/quri/test_sampler.py",
        "docs/compatibility.md",
    ],
)
def test_metal_facing_paths_require_metal_gate(git_repo: GitRepo, path: str) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({path: "changed\n"})

    classified = output(git_repo.classify(base, head))

    assert classified["metal_required"] is True
    assert path in classified["metal_reason"]


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "docs/reviews/audit.md",
        "examples/bell_state.py",
        "tests/reference/test_cpu.py",
        "tests/support/qulomb_reference/simulator.py",
    ],
)
def test_known_non_metal_paths_do_not_require_metal(git_repo: GitRepo, path: str) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({path: "changed\n"})

    classified = output(git_repo.classify(base, head))

    assert classified["metal_required"] is False
    assert classified["metal_reason"] == "no Metal-facing paths changed"


def test_unknown_path_requires_metal_gate(git_repo: GitRepo) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({"new_component.xyz": "changed\n"})

    classified = output(git_repo.classify(base, head))

    assert classified["metal_required"] is True
    assert classified["metal_reason"] == "unknown path requires Metal gate: new_component.xyz"


@pytest.fixture
def classifier_module() -> ModuleType:
    spec = util.spec_from_file_location("classify_changes", CLASSIFIER)
    assert spec is not None
    assert spec.loader is not None
    module = util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_markdown_content_change_is_lightweight(git_repo: GitRepo) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({"README.md": "# After\n"})

    classified = output(git_repo.classify(base, head))

    assert classified == {
        "base": base,
        "docs_examples_required": True,
        "ecosystem_audit_python_required": False,
        "ecosystem_audit_rust_required": False,
        "head": head,
        "latest_rust_required": False,
        "metal_reason": "no Metal-facing paths changed",
        "metal_required": False,
        "markdown_only": True,
        "msrv_required": False,
        "paths": ["README.md"],
        "quri_forward_required": False,
        "quri_matrix_required": False,
        "reason": "all changed paths are Markdown files",
        "workflow_lint_required": False,
    }


@pytest.mark.parametrize("path", ["README.md", "docs/user_guide.md"])
def test_documentation_entry_changes_request_focused_cpu_examples(
    git_repo: GitRepo, path: str
) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({path: "# Example\n"})

    classified = output(git_repo.classify(base, head))

    assert classified["markdown_only"] is True
    assert classified["docs_examples_required"] is True


def test_other_markdown_changes_skip_focused_cpu_examples(git_repo: GitRepo) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({"docs/notes.md": "# Note\n"})

    classified = output(git_repo.classify(base, head))

    assert classified["markdown_only"] is True
    assert classified["docs_examples_required"] is False


def test_code_change_requires_full_gate(git_repo: GitRepo) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({"python/example.py": "value = 1\n"})

    classified = output(git_repo.classify(base, head))

    assert classified["markdown_only"] is False
    assert classified["metal_required"] is True
    assert classified["paths"] == ["python/example.py"]
    assert classified["reason"] == "path is not Markdown: python/example.py"


@pytest.mark.parametrize(
    ("path", "flag"),
    [
        (".github/actionlint.yaml", "workflow_lint_required"),
        (".github/workflows/ci.yml", "workflow_lint_required"),
        ("scripts/ci/check.sh", "workflow_lint_required"),
        ("crates/qulomb-core/src/lib.rs", "msrv_required"),
        ("Cargo.toml", "msrv_required"),
        ("Cargo.toml", "ecosystem_audit_rust_required"),
        ("crates/qulomb-core/Cargo.toml", "ecosystem_audit_rust_required"),
        ("pyproject.toml", "quri_matrix_required"),
        ("pyproject.toml", "ecosystem_audit_python_required"),
        ("uv.lock", "quri_matrix_required"),
        ("uv.lock", "ecosystem_audit_python_required"),
        ("python/qulomb_quri/adapter.py", "quri_matrix_required"),
    ],
)
def test_behavioral_tier_is_selected_by_its_dependency_boundary(
    git_repo: GitRepo, path: str, flag: str
) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({path: "changed\n"})

    classified = output(git_repo.classify(base, head))

    assert classified[flag] is True


def test_manifest_audit_keeps_rust_and_python_ecosystems_separate(git_repo: GitRepo) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({"Cargo.toml": "[workspace]\n", "pyproject.toml": "[project]\n"})

    classified = output(git_repo.classify(base, head))

    assert classified["ecosystem_audit_rust_required"] is True
    assert classified["ecosystem_audit_python_required"] is True


def test_rust_ecosystem_audit_ignores_crate_source_changes(git_repo: GitRepo) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({"crates/qulomb-core/src/lib.rs": "changed\n"})

    classified = output(git_repo.classify(base, head))

    assert classified["ecosystem_audit_rust_required"] is False


def test_manual_force_full_enables_forward_and_latest_stable_tiers(git_repo: GitRepo) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({"README.md": "# After\n"})

    classified = output(git_repo.classify(base, head, force_full="manual dispatch"))

    for flag in (
        "ecosystem_audit_python_required",
        "ecosystem_audit_rust_required",
        "latest_rust_required",
        "msrv_required",
        "quri_forward_required",
        "quri_matrix_required",
        "workflow_lint_required",
    ):
        assert classified[flag] is True


@pytest.mark.parametrize("operation", ["addition", "deletion", "rename"])
def test_markdown_file_operations_are_lightweight(git_repo: GitRepo, operation: str) -> None:
    base = git_repo.commit({"README.md": "# Readme\n", "old.md": "# Old\n"})
    if operation == "addition":
        head = git_repo.commit({"new.md": "# New\n"})
        expected_paths = {"new.md"}
    elif operation == "deletion":
        head = git_repo.commit({"old.md": None})
        expected_paths = {"old.md"}
    else:
        head = git_repo.rename("old.md", "new.md")
        expected_paths = {"old.md", "new.md"}

    classified = output(git_repo.classify(base, head))

    assert classified["markdown_only"] is True
    assert set(classified["paths"]) == expected_paths


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("guide.md", "guide.py"),
        ("guide.py", "guide.md"),
    ],
)
def test_rename_between_markdown_and_code_requires_full_gate(
    git_repo: GitRepo, old: str, new: str
) -> None:
    base = git_repo.commit({old: "same content\n"})
    head = git_repo.rename(old, new)

    classified = output(git_repo.classify(base, head))

    assert classified["markdown_only"] is False
    assert classified["metal_required"] is True
    assert set(classified["paths"]) == {old, new}


def test_rename_from_metal_path_checks_both_sides(git_repo: GitRepo) -> None:
    base = git_repo.commit({"crates/qulomb-core/src/simulator/metal.rs": "old\n"})
    head = git_repo.rename(
        "crates/qulomb-core/src/simulator/metal.rs",
        "examples/metal_snapshot.rs",
    )

    classified = output(git_repo.classify(base, head))

    assert classified["metal_required"] is True
    assert set(classified["paths"]) == {
        "crates/qulomb-core/src/simulator/metal.rs",
        "examples/metal_snapshot.rs",
    }


def test_delete_metal_path_requires_metal_gate(git_repo: GitRepo) -> None:
    base = git_repo.commit({"tests/metal/test_runtime.py": "old\n"})
    head = git_repo.commit({"tests/metal/test_runtime.py": None})

    classified = output(git_repo.classify(base, head))

    assert classified["metal_required"] is True
    assert classified["paths"] == ["tests/metal/test_runtime.py"]


@pytest.mark.parametrize("path", ["UPPER.MD", "Mixed.Md"])
def test_markdown_extension_is_case_insensitive(git_repo: GitRepo, path: str) -> None:
    base = git_repo.commit({"README.md": "# Readme\n"})
    head = git_repo.commit({path: "# Document\n"})

    classified = output(git_repo.classify(base, head))

    assert classified["markdown_only"] is True
    assert classified["paths"] == [path]


def test_empty_diff_requires_full_gate(git_repo: GitRepo) -> None:
    commit = git_repo.commit({"README.md": "# Readme\n"})

    classified = output(git_repo.classify(commit, commit))

    assert classified["markdown_only"] is False
    assert classified["paths"] == []
    assert classified["reason"] == "diff is empty"


@pytest.mark.parametrize(
    "path",
    [
        "docs/space name.md",
        "docs/tab\tname.md",
        "docs/newline\nname.md",
    ],
)
def test_special_characters_in_markdown_paths_are_parsed(git_repo: GitRepo, path: str) -> None:
    base = git_repo.commit({"README.md": "# Readme\n"})
    head = git_repo.commit({path: "# Document\n"})

    classified = output(git_repo.classify(base, head))

    assert classified["markdown_only"] is True
    assert classified["paths"] == [path]


def test_symlink_addition_requires_full_gate(git_repo: GitRepo) -> None:
    base = git_repo.commit({"README.md": "# Readme\n", "target.md": "# Target\n"})
    head = git_repo.add_symlink("link.md", "target.md")

    classified = output(git_repo.classify(base, head))

    assert classified["markdown_only"] is False
    assert classified["metal_required"] is True
    assert classified["paths"] == ["link.md"]
    assert classified["reason"] == "symlink change requires full gate: link.md"


def test_symlink_change_requires_full_gate(git_repo: GitRepo) -> None:
    git_repo.commit({"first.md": "# First\n", "second.md": "# Second\n"})
    base = git_repo.add_symlink("link.md", "first.md")
    (git_repo.path / "link.md").unlink()
    head = git_repo.add_symlink("link.md", "second.md")

    classified = output(git_repo.classify(base, head))

    assert classified["markdown_only"] is False
    assert classified["metal_required"] is True
    assert classified["reason"] == "symlink change requires full gate: link.md"


def test_regular_file_replaced_by_symlink_requires_full_gate(git_repo: GitRepo) -> None:
    base = git_repo.commit({"guide.md": "# Guide\n", "target.md": "# Target\n"})
    (git_repo.path / "guide.md").unlink()
    head = git_repo.add_symlink("guide.md", "target.md")

    classified = output(git_repo.classify(base, head))

    assert classified["markdown_only"] is False
    assert classified["metal_required"] is True
    assert classified["paths"] == ["guide.md"]
    assert classified["reason"] == "symlink change requires full gate: guide.md"


def test_executable_bit_change_requires_full_gate(git_repo: GitRepo) -> None:
    base = git_repo.commit({"guide.md": "# Guide\n"})
    head = git_repo.change_mode("guide.md", stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)

    classified = output(git_repo.classify(base, head))

    assert classified["markdown_only"] is False
    assert classified["metal_required"] is True
    assert classified["paths"] == ["guide.md"]
    assert classified["reason"] == "mode change requires full gate: guide.md"


def test_executable_markdown_content_change_requires_full_gate(git_repo: GitRepo) -> None:
    base = git_repo.commit({"guide.md": "# Before\n"})
    git_repo.change_mode("guide.md", stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    base = git_repo.git("rev-parse", "HEAD").stdout.strip()
    head = git_repo.commit({"guide.md": "# After\n"})

    classified = output(git_repo.classify(base, head))

    assert classified["markdown_only"] is False
    assert classified["metal_required"] is True
    assert classified["paths"] == ["guide.md"]
    assert classified["reason"] == "mode change requires full gate: guide.md"


def test_gitlink_markdown_requires_full_gate(git_repo: GitRepo) -> None:
    first_target = git_repo.commit({"README.md": "# Before\n"})
    second_target = git_repo.commit({"README.md": "# After\n"})
    base = git_repo.add_gitlink("dependency.md", first_target)
    head = git_repo.add_gitlink("dependency.md", second_target)

    classified = output(git_repo.classify(base, head))

    assert classified["markdown_only"] is False
    assert classified["metal_required"] is True
    assert classified["paths"] == ["dependency.md"]
    assert classified["reason"] == "mode change requires full gate: dependency.md"


@pytest.mark.parametrize(
    "path",
    [
        "CONTRIBUTING.md",
        "docs/compatibility.md",
        "docs/quri_gate_compatibility.md",
    ],
)
def test_contract_markdown_requires_full_gate(git_repo: GitRepo, path: str) -> None:
    base = git_repo.commit({path: "# Before\n"})
    head = git_repo.commit({path: "# After\n"})

    classified = output(git_repo.classify(base, head))

    assert classified["markdown_only"] is False
    assert classified["paths"] == [path]
    assert classified["reason"] == f"contract Markdown requires full gate: {path}"


def test_force_full_uses_reason_after_diff_check(git_repo: GitRepo) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({"README.md": "# After\n"})

    classified = output(git_repo.classify(base, head, force_full="manual dispatch"))

    assert classified["markdown_only"] is False
    assert classified["paths"] == ["README.md"]
    assert classified["reason"] == "manual dispatch"


def test_force_full_reason_is_used_when_diff_cannot_be_parsed(
    classifier_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(classifier_module, "_git_diff", lambda *args: b"invalid")

    classified = classifier_module._classify("base", "head", "manual dispatch")

    assert classified["markdown_only"] is False
    assert classified["paths"] == []
    assert classified["reason"] == "manual dispatch"


def test_diff_parse_failure_requires_metal_gate(
    classifier_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(classifier_module, "_git_diff", lambda *args: b"invalid")

    classified = classifier_module._classify("base", "head", None)

    assert classified["metal_required"] is True
    assert classified["metal_reason"].startswith("diff could not be parsed:")


def test_force_full_requires_metal_gate_even_for_markdown(
    git_repo: GitRepo,
) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({"README.md": "# After\n"})

    classified = output(git_repo.classify(base, head, force_full="workflow_dispatch"))

    assert classified["metal_required"] is True
    assert classified["metal_reason"] == "workflow_dispatch"


def test_empty_force_full_reason_uses_fallback(git_repo: GitRepo) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({"README.md": "# After\n"})

    classified = output(git_repo.classify(base, head, force_full=""))

    assert classified["markdown_only"] is False
    assert classified["paths"] == ["README.md"]
    assert classified["reason"] == "full gate forced without a reason"


def test_option_like_base_fails_without_git_option_side_effect(git_repo: GitRepo) -> None:
    head = git_repo.commit({"README.md": "# Readme\n"})
    side_effect = git_repo.path / "created-by-option.md"

    result = subprocess.run(
        [
            sys.executable,
            str(CLASSIFIER),
            "--base=--output=created-by-option.md",
            "--head",
            head,
        ],
        cwd=git_repo.path,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    classified = json.loads(result.stdout)
    assert classified["metal_required"] is True
    assert classified["paths"] == []
    assert not side_effect.exists()


@pytest.mark.parametrize("unresolved", ["base", "head"])
def test_unresolvable_revision_requires_metal_gate(git_repo: GitRepo, unresolved: str) -> None:
    head = git_repo.commit({"README.md": "# Readme\n"})
    base_arg = "missing-base" if unresolved == "base" else head
    head_arg = "missing-head" if unresolved == "head" else head

    result = git_repo.classify(base_arg, head_arg)

    assert result.returncode == 0, result.stderr
    classified = json.loads(result.stdout)
    assert classified["metal_required"] is True
    assert classified["metal_reason"].startswith("diff could not be resolved:")
    assert classified["paths"] == []


@pytest.mark.parametrize(
    ("invalid_content", "expected_error"),
    [
        ("# Heading \n", "trailing whitespace"),
        (
            "<<<<<<< ours\ncontent\n=======\nother\n>>>>>>> theirs\n",
            "leftover conflict marker",
        ),
    ],
)
def test_diff_check_failure_exits_nonzero(
    git_repo: GitRepo, invalid_content: str, expected_error: str
) -> None:
    base = git_repo.commit({"README.md": "# Before\n"})
    head = git_repo.commit({"README.md": invalid_content})

    result = git_repo.classify(base, head, force_full="manual dispatch")

    assert result.returncode != 0
    assert result.stdout == ""
    assert expected_error in result.stderr
