"""Reuse the audited host-cache and raw result projections in the CPU gate."""

import sys
from pathlib import Path

from extract_host_state_numbers import check_publication, lower


def _main(root: Path, output: Path) -> None:
    host = lower(
        (root / "crates/qulomb-python/src/statevector.rs").read_text(),
        (root / "python/qulomb/statevector.py").read_text(),
    )
    amp = next(line for line in host.splitlines() if line.startswith("def sourceAmp "))
    (output / "CpuOutcomeHost.lean").write_text(
        "import HostSnapshot\n"
        + "\nnamespace HostStateNumbers\n"
        + amp
        + "\n"
        + "end HostStateNumbers\n"
        + check_publication(root)
    )


if __name__ == "__main__":
    _main(*map(Path, sys.argv[1:]))
