"""Stage a controlled allocation error in a disposable source archive, not in Qulomb."""

import argparse
from pathlib import Path


def stage_copy(source: Path, *, wrong_cause: bool) -> None:
    """Fail the first two-element result allocation, without allocating memory."""
    rust = source / "crates/qulomb-python/src/statevector.rs"
    if (source / ".git").exists():
        raise SystemExit("use a disposable git archive, not a repository or worktree")
    original = rust.read_text(encoding="utf-8")
    anchor = "    let mut values = Vec::new();\n    values\n        .try_reserve_exact(len)"
    if original.count(anchor) != 1:
        raise SystemExit("expected one actual host result reservation")
    injection = """    static FAIL_ONCE: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);
    if len == 2 && !FAIL_ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return Err(CoreError::ResourceAllocationFailed {
            requested_bytes,
            message: "controlled host result reserve failure".to_owned(),
        });
    }
"""
    rust.write_text(original.replace(anchor, injection + anchor), encoding="utf-8")
    if wrong_cause:
        error = source / "crates/qulomb-python/src/error.rs"
        original = error.read_text(encoding="utf-8")
        positive = 'format!("resource allocation failed for {requested_bytes} bytes")'
        if original.count(positive) != 1:
            raise SystemExit("expected one native allocation message")
        negative = 'format!("resource allocation failed for {} bytes", requested_bytes + 1)'
        error.write_text(original.replace(positive, negative), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--wrong-cause", action="store_true")
    args = parser.parse_args()
    stage_copy(args.source, wrong_cause=args.wrong_cause)
