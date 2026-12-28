"""Interpret only the locked NumPy scalar multinomial loop and its tested last-slot choice."""

import hashlib
import re
import sys
import tarfile
import tomllib
from pathlib import Path

VERSION = "2.5.5"
DIST = "numpy/random/src/distributions/distributions.c"
GENER = "numpy/random/_generator.pyx"
TYPES = "numpy/_core/include/numpy/random/distributions.h"
BIND = "numpy/random/c_distributions.pxd"
BUILD = "numpy/random/meson.build"


def _source(lock: Path, archive: Path) -> str:
    packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
    (numpy,) = [package for package in packages if package["name"] == "numpy"]
    digester = hashlib.sha256()
    with archive.open("rb") as raw:
        hashlib.file_digest(raw, lambda: digester)
    if numpy["version"] != VERSION or numpy["sdist"]["hash"] != f"sha256:{digester.hexdigest()}":
        raise ValueError("NumPy archive does not match the locked 2.5.5 sdist")
    with tarfile.open(archive, "r:gz") as tar:
        files = []
        for path in (DIST, GENER, TYPES, BIND, BUILD):
            item = tar.getmember(f"numpy-{VERSION}/{path}")
            if not item.isfile() or item.size > 1024 * 1024:
                raise ValueError(f"unexpected NumPy source member: {path}")
            data = tar.extractfile(item)
            if data is None:
                raise ValueError(f"missing NumPy source member: {path}")
            raw_source = data.read()
            files.append(raw_source.decode())
            print(f"{hashlib.sha256(raw_source).hexdigest()}  {path}")
    dist, generator, types, binding, build = files
    (scalar,) = re.findall(
        r"(?ms)^    def multinomial\(self, object n, object pvals, size=None\):.*?"
        r"^        return multin$",
        generator,
    )
    (actual,) = re.findall(r"(?ms)^void random_multinomial\(.*?^\}$", dist)
    for text, fragment in (
        (types, "#else\n#define RAND_INT_TYPE int64_t\n#define RAND_INT_MAX INT64_MAX"),
        (binding, "void random_multinomial(bitgen_t *bitgen_state, int64_t n, int64_t *mnix,"),
        (build, "['_generator', fs.copyfile('_generator.pyx'), [], [npyrandom_lib, npymath_lib]]"),
        (
            scalar,
            "on = <np.ndarray>np.PyArray_FROM_OTF(n,\n"
            "                                             np.NPY_INT64,",
        ),
        (scalar, "d = parr.shape[ndim - 1] if ndim >= 1 else 0\n        if d == 0:"),
        (scalar, "check_array_constraint(parr, 'pvals', CONS_BOUNDED_0_1)"),
        (scalar, "kahan_sum(pix + offset, d-1) > (1.0 + 1e-12)"),
        (scalar, "if np.PyArray_NDIM(on) != 0 or ndim > 1: # vector"),
        (scalar, "if size is None:\n            shape = (d,)"),
        (scalar, "np.zeros(shape, dtype=np.int64)\n        mnarr"),
        (scalar, "ni = n\n        check_constraint(ni, 'n', CONS_NON_NEGATIVE)"),
        (scalar, "with self.lock, nogil:\n            for _i in range(sz // d):"),
        (scalar, "random_multinomial(&self._bitgen, ni, &mnix[offset], pix, d, &self._binomial)"),
    ):
        if text.count(fragment) != 1:
            raise ValueError(f"changed NumPy scalar multinomial operation: {fragment}")
    return actual


def _emit(actual: str, out: Path) -> None:
    # This frame writes at the same j used to read pix[j] and never resets
    # either pointer. The tuple is its count and continuation: only a visit
    # with shots left can use the next remaining probability.
    frame = """void random_multinomial(bitgen_t *bitgen_state, RAND_INT_TYPE n,
                        RAND_INT_TYPE *mnix, double *pix, npy_intp d,
                        binomial_t *binomial) {
  double remaining_p = 1.0;
  npy_intp j;
  RAND_INT_TYPE dn = n;
  for (j = 0; j < (d - 1); j++) {
    mnix[j] = random_binomial(bitgen_state, pix[j] / remaining_p, dn, binomial);
    dn = dn - mnix[j];
    if (dn <= 0) {
      break;
    }
    remaining_p -= pix[j];
  }
  if (dn > 0) {
"""
    end = "\n  }\n}"
    if not actual.startswith(frame) or not actual.endswith(end):
        raise ValueError("changed NumPy scalar binomial frame or retained state")
    assignment = actual[len(frame) : -len(end)]
    if assignment == "      mnix[d - 1] = dn;":
        slot, argument, add = "width - 1", "_width", "false"
    elif assignment == "      if (d > 1) { mnix[d - 2] += dn; } else { mnix[d - 1] = dn; }":
        slot, argument, add = (
            "if width > 1 then width - 2 else width - 1",
            "width",
            "decide (width > 1)",
        )
    else:
        raise ValueError("unknown final multinomial store")
    (out / "HostMultinomialSource.lean").write_text(
        "import Std\n\n"
        "def numpyVisit {G : Type} (draw : G → Nat → Rat → Prod Nat G)\n"
        "    (divide sub : Rat → Rat → Rat) (gen : G) (shots : Nat) (current mass : Rat) :\n"
        "    Prod Nat (Prod Nat (Prod Rat G)) :=\n"
        "  let (count, updated) := draw gen shots (divide current mass)\n"
        "  (count, shots - count, sub mass current, updated)\n\n"
        f"def numpyResidualIndex (width : Nat) : Nat := {slot}\n"
        f"def numpyResidualAdd ({argument} : Nat) : Bool := {add}\n"
    )
    (out / "draw.inc").write_text(actual + "\n")


if __name__ == "__main__":
    lock, archive, out = map(Path, sys.argv[1:])
    stock = _source(lock, archive)
    _emit(stock, out)
    negative = out / "wrong"
    negative.mkdir()
    _emit(
        stock.replace(
            "      mnix[d - 1] = dn;",
            "      if (d > 1) { mnix[d - 2] += dn; } else { mnix[d - 1] = dn; }",
        ),
        negative,
    )
