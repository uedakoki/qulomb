import json
import re
import subprocess
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_ROOT = REPO_ROOT / ".github" / "workflows"

_ACTION_USE_RE = re.compile(
    r"^\s*(?:-\s+)?uses:\s+([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+)@"
    r"([0-9a-f]{40})\s+#\s+(v[0-9][0-9A-Za-z_.+-]*)\s*$"
)


def test_expected_workspace_files_exist() -> None:
    assert (REPO_ROOT / "Cargo.toml").exists()
    assert (REPO_ROOT / "pyproject.toml").exists()
    assert (REPO_ROOT / "crates/qulomb-core/Cargo.toml").exists()
    assert (REPO_ROOT / "crates/qulomb-python/Cargo.toml").exists()


def test_expected_toolchain_files_exist() -> None:
    assert (REPO_ROOT / "flake.nix").exists()
    assert (REPO_ROOT / "flake.lock").exists()
    assert (REPO_ROOT / "justfile").exists()
    assert (REPO_ROOT / ".pre-commit-config.yaml").exists()


def test_workflow_actions_are_immutable_and_tagged() -> None:
    workflow_files = sorted(WORKFLOWS_ROOT.rglob("*.yml")) + sorted(WORKFLOWS_ROOT.rglob("*.yaml"))
    assert workflow_files, "at least one workflow is required"

    action_count = 0
    for workflow in workflow_files:
        for line_number, line in enumerate(workflow.read_text().splitlines(), start=1):
            if line.lstrip().startswith("#") or "uses:" not in line:
                continue
            match = _ACTION_USE_RE.fullmatch(line)
            assert match is not None, (
                f"{workflow.relative_to(REPO_ROOT)}:{line_number} must pin an action to a "
                "40-hex commit SHA and include its release tag comment"
            )
            action_count += 1

    assert action_count > 0


def test_dependabot_is_weekly_grouped_and_bounded() -> None:
    config_path = REPO_ROOT / ".github" / "dependabot.yml"
    config = config_path.read_text()

    assert re.search(r"^version:\s*2\s*$", config, re.MULTILINE)
    ecosystems = re.findall(r"^  - package-ecosystem:\s*(\S+)\s*$", config, re.MULTILINE)
    assert ecosystems == ["github-actions", "cargo", "uv"]
    assert config.count("    directory: /") == 3
    assert config.count("      interval: weekly") == 3
    assert re.search(r"^    open-pull-requests-limit:\s*1\s*$", config, re.MULTILINE)
    assert config.count("    open-pull-requests-limit: 2") == 2
    assert '          - "cubecl*"' in config
    assert '          - "quri-parts-*"' in config
    assert config.count('          - "*"') == 3
    assert "auto-merge" not in config

    for forbidden in ("auto-merge", "permissions:", "contents: write", "pull-requests: write"):
        assert forbidden not in config


def test_dependency_audit_tools_are_nix_managed() -> None:
    flake = (REPO_ROOT / "flake.nix").read_text()
    for tool in ("cargo-deny", "actionlint", "shellcheck"):
        assert re.search(rf"^\s+{re.escape(tool)}\s*$", flake, re.MULTILINE)


def test_deny_config_keeps_license_compliance_undecided() -> None:
    deny = tomllib.loads((REPO_ROOT / "deny.toml").read_text())
    assert deny["graph"]["all-features"] is True
    assert deny["bans"]["multiple-versions"] == "warn"
    assert "licenses" not in deny


def test_agent_preflight_recipe_is_listed_and_read_only() -> None:
    result = subprocess.run(
        ["just", "--list"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "agent-preflight" in result.stdout

    justfile = (REPO_ROOT / "justfile").read_text()
    recipe_start = justfile.index("agent-preflight:\n")
    recipe = justfile[recipe_start : justfile.index("\n\n", recipe_start)]

    assert "set -eu" in recipe
    assert "git status --short --branch" in recipe
    assert "git remote -v" in recipe
    assert "just metal-doctor" in recipe
    assert "nix develop" not in recipe
    for forbidden in ("chmod", "chown", "git add", "git commit", "git push", "rm "):
        assert forbidden not in recipe


def test_metal_verification_recipe_is_feature_pinned_and_gated() -> None:
    justfile = (REPO_ROOT / "justfile").read_text()
    recipe_start = justfile.index("test-metal:\n")
    recipe = justfile[recipe_start : justfile.index("\n\n", recipe_start)]

    assert (
        recipe
        == "test-metal:\n    uv run --locked --no-sync python -m tools.diagnostics test-metal"
    )


def test_project_python_version_is_pinned() -> None:
    assert (REPO_ROOT / ".python-version").read_text().strip() == "3.13"


def test_cargo_workspace_metadata_loads() -> None:
    result = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_python_and_cargo_versions_use_one_workspace_source() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    assert pyproject["project"]["dynamic"] == ["version"]
    assert pyproject["project"]["requires-python"] == ">=3.12"

    workspace = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text())
    workspace_version = workspace["workspace"]["package"]["version"]
    assert workspace["workspace"]["package"] == {
        "version": workspace_version,
        "edition": "2021",
        "rust-version": "1.85",
        "repository": "https://github.com/uedakoki/qulomb",
        "license": "Apache-2.0",
        "authors": ["UEDA, Koki"],
    }
    assert workspace["profile"]["release"] == {
        "codegen-units": 1,
        "lto": "thin",
        "strip": "symbols",
    }

    metadata = json.loads(
        subprocess.run(
            ["cargo", "metadata", "--no-deps", "--format-version", "1"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert {package["version"] for package in metadata["packages"]} == {workspace_version}
