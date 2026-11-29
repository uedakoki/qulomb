# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#   "marimo==0.25.1",
#   "qulomb[quri]==0.1.0a1",
#   "quri-parts-chem==0.27.0",
#   "quri-parts-openfermion==0.27.0",
#   "quri-parts-pyscf==0.27.0",
#   "pyscf==2.14.0",
#   "matplotlib==3.11.2",
#   "numpy==2.5.3",
#   "quri-parts-core==0.27.0",
#   "quri-parts-circuit==0.27.0",
#   "quri-parts-rust==0.27.0",
#   "qulacs==0.6.14",
#   "quri-parts-qulacs==0.27.0",
# ]
# [tool.uv.sources]
# qulomb = { path = ".wheels/qulomb-0.1.0a1-cp313-cp313-macosx_27_0_arm64.whl" }
# ///

"""Launch the notebook in the current candidate's independent uv environment."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    notebook = Path(__file__).with_name("chemistry.py")
    args = sys.argv[1:] or ["edit"]
    if "--sandbox" in args:
        raise SystemExit("Use this launcher's current environment without --sandbox")
    # One environment: the UI has no competing script metadata or lock.
    prefix_length = 2 if args[0] == "export" else 1
    command, options = args[:prefix_length], args[prefix_length:]
    raise SystemExit(
        subprocess.call([sys.executable, "-m", "marimo", *command, str(notebook), *options])
    )
