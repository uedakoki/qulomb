"""Supply independent, tiny QLNC frames in a disposable CPU wheel build only."""

import argparse
import struct
import zlib
from pathlib import Path

_PRODUCER = """core_bridge::compact_sample_counts(
                    self.device,
                    self.precision,
                    &circuit.inner,
                    shots,
                    seed,
                    &initial_state,
                )"""

_INJECT = """{
                    let _ = (seed, &initial_state);
                    let payload: &[u8] = match shots {
                        7 | 9 => include_bytes!("qlnc-probe-valid.bin"),
                        8 => include_bytes!("qlnc-probe-crc.bin"),
                        _ => return Err(CoreError::BackendExecutionFailed(
                            "unexpected isolated QLNC probe request".to_owned(),
                        )),
                    };
                    Ok(core_bridge::CompactSampleCountsCoreResult {
                        payload: payload.to_vec(),
                        host_device_transfer_seconds: 0.0,
                        host_device_transfer_bytes: payload.len(),
                        encode_seconds: 0.0,
                    })
                }"""


def _frames() -> tuple[bytes, bytes]:
    def frame(shots: int) -> bytes:
        body = struct.pack(
            "<4s6B3H2Q4I", b"QLNC", 1, 32, 4, 4, 1, 1, 0, 2, 0, 2, shots, 1, 2, 3, shots - 2
        )
        return body + struct.pack("<I", zlib.crc32(body))

    # The second frame otherwise matches its own request; a bypassed checksum
    # must produce an observable wrong success, not a second kind of error.
    matching = frame(8)
    return frame(7), matching[:-1] + bytes((matching[-1] ^ 1,))


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    root = args.archive.resolve()
    if (root / ".git").exists() or (root / ".git").is_symlink():
        raise SystemExit("pass a disposable git archive, never a checkout or worktree")
    path = root / "crates/qulomb-python/src/simulator.rs"
    text = path.read_text(encoding="utf-8")
    start, end = "    fn sample_compact_counts<'py>(", "    fn _sample_compact_counts_details<'py>("
    if text.count(start) != 1 or text.count(end) != 1:
        raise SystemExit("production compact method not found exactly once")
    lo, hi = text.index(start), text.index(end)
    method = text[lo:hi]
    if method.count(_PRODUCER) != 1 or method.count(".map_err(to_py_err)?;") != 2:
        raise SystemExit("review production injection point and unchanged error mapping")
    for name, frame in zip(("valid", "crc"), _frames(), strict=True):
        with path.with_name(f"qlnc-probe-{name}.bin").open("xb") as f:
            f.write(frame)
        print(f"{name}: {frame.hex()}")
    path.write_text(text[:lo] + method.replace(_PRODUCER, _INJECT) + text[hi:], encoding="utf-8")


if __name__ == "__main__":
    _main()
