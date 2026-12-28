"""Make isolated source edits that the native density proof must reject."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from lower_gpu_density import extract, lower
from lower_gpu_density_host import SOURCE, check


def replace_once(text: str, old: str, new: str) -> str:
    """Refuse a stale example rather than testing an unchanged source."""
    if text.count(old) != 1:
        raise ValueError(f"negative example drifted: {old}")
    return text.replace(old, new)


def negative_host(root: Path) -> None:
    """Reject width, ordered target, and complex coefficient binding regressions."""
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        paths = (
            "statevector.rs",
            "simulator/density.rs",
            "simulator/metal/resource.rs",
            "simulator/metal/readback.rs",
            "simulator/metal/density.rs",
            "simulator/runtime/cuda/kernels.rs",
            "simulator/runtime/cuda/density.rs",
            "simulator/runtime/cuda/resource.rs",
        )
        for name in paths:
            dest = scratch / SOURCE / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text((root / SOURCE / name).read_text())
        for name in ("simulator/metal/density.rs", "simulator/runtime/cuda/kernels.rs"):
            dest = scratch / SOURCE / name
            unmodified = dest.read_text()
            dest.write_text(
                replace_once(unmodified, "matrix_len.max(matrix_elements)", "matrix_len")
            )
            try:
                check(scratch)
            except ValueError as error:
                if "selected width" not in str(error):
                    raise
                print(f"{name}: original one-plane width rejected")
            else:
                raise ValueError(f"{name}: missing coefficient width was accepted")
            dest.write_text(unmodified)

        for name in ("simulator/metal/resource.rs", "simulator/runtime/cuda/kernels.rs"):
            dest = scratch / SOURCE / name
            unmodified = dest.read_text()
            body = extract(unmodified, "required_address_type")
            early = body.replace("{", "{ return AddressType::U32;", 1)
            dest.write_text(replace_once(unmodified, body, early))
            try:
                check(scratch)
            except ValueError as error:
                if "width decision" not in str(error):
                    raise
                print(f"{name}: early width override rejected")
            else:
                raise ValueError(f"{name}: ignored width calculation")
            dest.write_text(unmodified)

        order = "for &target in channel.targets()"
        reversed_targets = order + ".iter().rev()"
        for name, function, original, mutant in (
            ("simulator/metal/density.rs", "launch_kraus_channel", order, reversed_targets),
            ("simulator/runtime/cuda/density.rs", "apply_kraus_channel", order, reversed_targets),
            (
                "simulator/metal/density.rs",
                "launch_kraus_channel",
                "f32::as_bytes(&kraus_re)",
                "f32::as_bytes(&kraus_im)",
            ),
            (
                "simulator/runtime/cuda/density.rs",
                "apply_kraus_channel",
                "let kraus_re = upload_kraus_plane(context, channel, false, matrix_elements)?;",
                "let kraus_re = upload_kraus_plane(context, channel, true, matrix_elements)?;",
            ),
        ):
            dest = scratch / SOURCE / name
            unmodified = dest.read_text()
            body = extract(unmodified, function)
            dest.write_text(replace_once(unmodified, body, replace_once(body, original, mutant)))
            try:
                check(scratch)
            except ValueError as error:
                if "ordered upload" not in str(error):
                    raise
                print(f"{name}: target order or real/imaginary upload change rejected: {mutant}")
            else:
                raise ValueError(f"{name}: incorrect {function} upload passed")
            dest.write_text(unmodified)

        for name, function, old, new, label in (
            (
                "simulator/metal/density.rs",
                "launch_diagonal",
                "required_address_type(matrix_len,",
                "required_address_type(len,",
                "diagonal width",
            ),
            (
                "simulator/runtime/cuda/kernels.rs",
                "launch_density_diagonal",
                "cuda_address_type(context, matrix_len,",
                "cuda_address_type(context, len,",
                "diagonal width",
            ),
            (
                "simulator/runtime/cuda/density.rs",
                "read_f32_as_f64",
                "if bytes.len() != expected_bytes {",
                "let bytes = vec![0; bytes.len()]; if bytes.len() != expected_bytes {",
                "raw diagonal readback",
            ),
        ):
            dest = scratch / SOURCE / name
            unmodified = dest.read_text()
            body = extract(unmodified, function)
            dest.write_text(replace_once(unmodified, body, replace_once(body, old, new)))
            try:
                check(scratch)
            except ValueError as error:
                if label not in str(error):
                    raise
                print(f"{name}: {function} diagonal data-route change rejected")
            else:
                raise ValueError(f"{name}: incorrect {function} data route passed")
            dest.write_text(unmodified)


def main(root: Path, mutated_cell: Path) -> None:
    """Lower a real wrong adjoint for Lean, and reject incorrect readback."""
    negative_host(root)
    text = (root / SOURCE / "kernels/density.rs").read_text()
    diagonal = extract(text, "density_diagonal_kernel")
    first_column = replace_once(diagonal, "index * len + index", "index * len")
    try:
        lower(replace_once(text, diagonal, first_column))
    except ValueError as error:
        if "diagonal read" not in str(error):
            raise
        print("diagonal offset drift rejected")
    else:
        raise ValueError("the first column was accepted as diagonal")

    sign = replace_once(
        text,
        "product_im * right_re - product_re * right_im",
        "product_im * right_re + product_re * right_im",
    )
    mutated_cell.write_text(lower(sign) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
