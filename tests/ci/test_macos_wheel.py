"""Exercise the macOS wheel gates without requiring a Metal host."""

import subprocess
import zipfile
from pathlib import Path

import pytest

from tools.dependencies import wheel_smoke
from tools.dependencies.macos_wheel import check_linkage


def test_probe_denies_build_machine_libraries(monkeypatch, tmp_path: Path) -> None:
    def run(command, **kwargs):
        assert command[:2] == ["/usr/bin/sandbox-exec", "-p"]
        for path in ("/nix", "/opt/homebrew", "/usr/local", "/checkout"):
            assert f'(subpath "{path}")' in command[2]
        return subprocess.CompletedProcess(command, 0, stdout="{}")

    monkeypatch.setattr(wheel_smoke.sys, "platform", "darwin")
    monkeypatch.setattr(wheel_smoke, "_run", run)
    wheel_smoke._probe(
        Path("python"), "pass", project_root=Path("/checkout"), cwd=tmp_path, deny_nix=True
    )


def test_macos_wheel_rejects_non_system_libraries(monkeypatch, tmp_path: Path) -> None:
    wheel = tmp_path / "qulomb.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("qulomb/_native.cpython-313-darwin.so", b"native")

    def otool(command, *, text):
        assert command[:2] == ["/usr/bin/otool", "-L"]
        assert Path(command[2]).read_bytes() == b"native"
        return (
            "native:\n\t@rpath/qulomb._native.cpython-313-darwin.so (compatibility version 0.0.0)\n"
            f"\t{library} (compatibility version 1.0.0, current version 1.5.7)\n"
        )

    monkeypatch.setattr(subprocess, "check_output", otool)
    library = "/usr/lib/libSystem.B.dylib"
    check_linkage(wheel)
    for prefix in ("/opt/homebrew/opt/zstd", "/usr/local", "/nix/store/zstd", "/another path"):
        library = f"{prefix}/lib/libzstd.1.dylib"
        with pytest.raises(ValueError, match="libzstd"):
            check_linkage(wheel)


def test_build_isolates_tracel_and_preserves_rust_caches(monkeypatch, tmp_path: Path) -> None:
    from tools.dependencies import macos_wheel

    home = tmp_path / "home"
    source = tmp_path / "checkout"
    wheel = tmp_path / "qulomb.whl"
    command = ["maturin", "build", "--out", str(tmp_path)]
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CARGO_HOME", "/custom/cargo")
    monkeypatch.delenv("RUSTUP_HOME", raising=False)
    monkeypatch.setenv("QULOMB_LLVM_BUILD", "cache")
    monkeypatch.setattr("sys.argv", ["macos_wheel", str(source), *command])
    calls = []

    def run(args, *, env, check):
        calls.append((args, env.copy()))
        if args[:2] == ["maturin", "build"]:
            wheel.touch()

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(macos_wheel, "check_linkage", lambda path: calls.append(path))
    macos_wheel.main()
    (prepare, initial), (build, env), checked = calls
    assert prepare == ["bash", "tools/dependencies/build_macos_llvm.sh"]
    assert initial["QULOMB_LLVM_BUILD"] == str(source / "cache")
    assert initial["HOME"] == str(home)
    assert build == [*command, "--", "-Clink-arg=-Wl,-S"]
    assert env["HOME"] == str(source / "cache" / "wheel-home")
    assert env["CARGO_HOME"] == "/custom/cargo"
    assert env["RUSTUP_HOME"] == str(home / ".rustup")
    assert checked == wheel
