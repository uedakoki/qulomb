"""Audit the emitted offline Vulkan kernel ABI and the signed result dataflow."""

import argparse
import re
import subprocess
from pathlib import Path

# Buffer count, access modes, workgroup size, compiler entrypoint prefix.
KERNELS = {
    "pair": ("ww", 64, "apply_single_qubit_kernel"),
    "cnot": ("ww", 64, "apply_cnot_kernel"),
    "prob": ("rro", 64, "probabilities_kernel"),
    "z": ("rro", 64, "z_expectation_contributions_kernel"),
    "sum": ("w", 64, "pairwise_sum_kernel"),
    "first": ("rro", 64, "first"),
    "next": ("w", 64, "next"),
    "finish_serial": ("wo", 1, "finish_serial"),
    "copy": ("ro", 1, "copy_expectation_scalar_kernel"),
}


def _require(test: bool, message: str) -> None:
    if not test:
        raise ValueError(message)


class _Module:
    """Small audited SPIR-V subset; a failed shape match halts the receipt."""

    def __init__(self, text: str) -> None:
        self.lines = [
            line.split() for line in text.splitlines() if line.strip() and not line.startswith(";")
        ]
        self.defs = {line[0]: line[2:] for line in self.lines if line[0].startswith("%")}

    def instructions(self, op: str) -> list[list[str]]:
        return [line[1:] for line in self.lines if line[0] == op]

    def args(self, name: str, op: str) -> list[str]:
        actual, *args = self.defs[name]
        _require(actual == op, f"{name}: expected {op}, got {actual}")
        return args

    def constant(self, name: str) -> str:
        return self.args(name, "OpConstant")[1]

    def offsets(self, struct: str) -> list[int]:
        offsets = {
            int(i): int(offset)
            for entity, i, deco, *args in self.instructions("OpMemberDecorate")
            if entity == struct and deco == "Offset"
            for (offset,) in [args]
        }
        return [offsets[i] for i in range(len(offsets))]

    def abi(self, access: str, width: int, entry: str, bits: int) -> str:
        _require(
            self.instructions("OpMemoryModel") == [["PhysicalStorageBuffer64", "Vulkan"]],
            "expected Vulkan physical storage pointers",
        )
        [(model, name, symbol, *_)] = self.instructions("OpEntryPoint")
        _require(model == "GLCompute" and symbol.startswith(f'"{entry}_'), "entrypoint")
        _require(
            self.instructions("OpExecutionMode") == [[name, "LocalSize", str(width), "1", "1"]],
            "workgroup",
        )
        [(push,)] = [
            (name,)
            for name, value in self.defs.items()
            if value[0] == "OpVariable" and value[-1] == "PushConstant"
        ]
        pointer, _ = self.args(push, "OpVariable")
        storage, struct = self.args(pointer, "OpTypePointer")
        _require(storage == "PushConstant", "argument mode")
        elements = self.args(struct, "OpTypeStruct")
        _require(len(elements) == len(access) + 1, "buffer pointer count + info")
        _require(
            self.offsets(struct) == [8 * i for i in range(len(elements))],
            "ordered argument slots must be consecutive 64-bit offsets",
        )
        decor = self.instructions("OpMemberDecorate")
        for pointer, role in zip(elements[:-1], access, strict=True):
            storage, plane = self.args(pointer, "OpTypePointer")
            _require(
                storage == "PhysicalStorageBuffer" and self.offsets(plane) == [0], "buffer base"
            )
            (array,) = self.args(plane, "OpTypeStruct")
            (element,) = self.args(array, "OpTypeRuntimeArray")
            _require(self.args(element, "OpTypeFloat") == [str(bits)], "wrong plane precision")
            _require(
                [array, "ArrayStride", str(bits // 8)] in self.instructions("OpDecorate"),
                "wrong element stride",
            )
            _require(([plane, "0", "NonWritable"] in decor) == (role == "r"), "read access")
            _require(([plane, "0", "NonReadable"] in decor) == (role == "o"), "write access")
        return push

    def loaded_from(self, name: str) -> list[str]:
        _, ptr, *_ = self.args(name, "OpLoad")
        return self.args(ptr, "OpInBoundsAccessChain")[1:]

    def storage_slot(self, name: str, push: str) -> int:
        handle, offset = self.defs[name][2:]
        _require(
            self.defs[name][0] == "OpInBoundsAccessChain" and self.constant(offset) == "0",
            "storage base",
        )
        root, slot = self.loaded_from(handle)
        _require(root == push, "storage buffer must come from this push argument")
        return int(self.constant(slot))

    def info_slot(self, name: str, push: str, slot: int) -> tuple[int, int]:
        info, group, field = self.loaded_from(name)
        root, pointer = self.loaded_from(info)
        _require(root == push and int(self.constant(pointer)) == slot, "info pointer")
        return int(self.constant(group)), int(self.constant(field))

    def target(self, ptr: str, push: str) -> tuple[int, str]:
        base, index = self.args(ptr, "OpInBoundsAccessChain")[1:]
        return self.storage_slot(base, push), index

    def value(self, loaded: str, push: str) -> tuple[int, str]:
        ptr = self.args(loaded, "OpLoad")[1]
        return self.target(ptr, push)

    def logical_word(self, name: str, push: str, group: int, slots: tuple[int, int]) -> None:
        wide = self.args(name, "OpUConvert")[1]
        _, low, shifted = self.args(wide, "OpBitwiseOr")
        _, high, amount = self.args(shifted, "OpShiftLeftLogical")
        _require(self.constant(amount) == "32", "logical high limb")
        limbs = [self.args(limb, "OpUConvert")[1] for limb in (low, high)]
        _require(
            tuple(self.info_slot(limb, push, 2) for limb in limbs)
            == ((group, slots[0]), (group, slots[1])),
            "logical low/high slot",
        )

    def check_cnot(self, push: str) -> None:
        stores = [
            (self.target(ptr, push), self.value(value, push))
            for ptr, value, *_ in self.instructions("OpStore")
        ]
        ((_, lo), (_, hi)) = stores[0]
        expected = {((p, a), (p, b)) for p in (0, 1) for a, b in ((lo, hi), (hi, lo))}
        _require(len(stores) == 4 and set(stores) == expected, "CNOT exchanges both planes")
        _, base, shift = self.args(hi, "OpBitwiseOr")
        _, one, target = self.args(shift, "OpShiftLeftLogical")
        _require(base == lo and self.constant(one) == "1", "CNOT flipped basis index")
        [(condition, _, a, b)] = [
            (name, *args[1:]) for name, args in self.defs.items() if args[0] == "OpLogicalAnd"
        ]
        _require(
            any(check[0] == condition for check in self.instructions("OpBranchConditional")),
            "CNOT guarded exchange",
        )
        for pred, scalar, slots in ((a, "1", (0, 1)), (b, "0", (2, 3))):
            _, tested, expected_bit = self.args(pred, "OpIEqual")
            _, moved, low_bit = self.args(tested, "OpBitwiseAnd")
            _, idx, axis = self.args(moved, "OpShiftRightLogical")
            _require(
                idx == lo
                and self.constant(expected_bit) == scalar
                and self.constant(low_bit) == "1",
                "CNOT control=1 / target=0",
            )
            self.logical_word(axis, push, 1, slots)
            if scalar == "0":
                _require(axis == target, "CNOT tests the same target it flips")

    def check_pair(self, push: str) -> None:
        stores = [
            (self.target(ptr, push), value) for ptr, value, *_ in self.instructions("OpStore")
        ]
        [(p0, lo), (p1, lo_im), (p2, hi), (p3, hi_im)] = [slot for slot, _ in stores]
        _require(
            (p0, p1, p2, p3) == (0, 1, 0, 1) and lo == lo_im and hi == hi_im,
            "pair SoA destinations",
        )
        _, left, stride = self.args(hi, "OpIAdd")
        _, block, rem = self.args(lo, "OpIAdd")
        _, div, doubled = self.args(block, "OpIMul")
        _, lane, by = self.args(div, "OpUDiv")
        _, mod_lane, mod_by = self.args(rem, "OpUMod")
        _, twice, two = self.args(doubled, "OpIMul")
        _require(
            (left, twice, mod_lane, mod_by, by) == (lo, stride, lane, stride, stride)
            and self.constant(two) == "2",
            "pair basis geometry",
        )
        self.logical_word(stride, push, 2, (0, 1))

        def term(coefficient: str, amplitude: str) -> tuple[int, int, int, str]:
            neg = self.defs[coefficient][0] == "OpFNegate"
            if neg:
                coefficient = self.args(coefficient, "OpFNegate")[1]
            group, slot = self.info_slot(coefficient, push, 2)
            _require(group == 1, "pair coefficient slot")
            return (-1 if neg else 1, slot, *self.value(amplitude, push))

        def row(name: str) -> list[tuple[int, int, int, str]]:
            op = self.defs[name][0]
            if op in {"OpFAdd", "OpFSub"}:
                _, left, right = self.args(name, op)
                factor = -1 if op == "OpFSub" else 1
                return row(left) + [(factor * sign, *args) for sign, *args in row(right)]
            _, library, operation, coefficient, amplitude, addend = self.args(name, "OpExtInst")
            _require(
                operation == "Fma"
                and self.args(library, "OpExtInstImport") == ['"GLSL.std.450"']
                and self.constant(addend) == "-0",
                "pair products must be rounded before summation",
            )
            return [term(coefficient, amplitude)]

        for output_row in range(2):
            for plane in range(2):
                expected = []
                for col, idx in enumerate((lo, hi)):
                    mr = 4 * output_row + 2 * col
                    expected.extend(
                        [
                            (1, mr, plane, idx),
                            (-1 if plane == 0 else 1, mr + 1, 1 - plane, idx),
                        ]
                    )
                _require(
                    sorted(row(stores[2 * output_row + plane][1])) == sorted(expected),
                    "complex matrix row",
                )

    def check_z(self, push: str) -> None:
        [(ptr, value, *_)] = self.instructions("OpStore")
        out, index = self.target(ptr, push)
        _require(out == 2, "Z store targets contribution plane")
        _, sign, probability = self.args(value, "OpFMul")
        _, condition, positive, negative = self.args(sign, "OpSelect")
        _require(
            (self.constant(positive), self.constant(negative)) == ("1", "-1"), "Z sign reversed"
        )
        _, bit, zero = self.args(condition, "OpIEqual")
        _require(self.constant(zero) == "0", "Z even condition")
        _, bits, one = self.args(bit, "OpBitwiseAnd")
        _require(self.constant(one) == "1", "Z low bit")
        for shift in ("1", "2", "4", "8", "16"):
            _, before, folded = self.args(bits, "OpBitwiseXor")
            _, before_shift, amount = self.args(folded, "OpShiftRightLogical")
            _require(
                before == before_shift and self.constant(amount) == shift, f"Z parity fold {shift}"
            )
            bits = before
        _, low, high = self.args(bits, "OpBitwiseXor")
        _, lo_index, lo_mask = self.args(low, "OpBitwiseAnd")
        _, hi_index, hi_mask = self.args(high, "OpBitwiseAnd")
        low_input = self.args(lo_index, "OpUConvert")[1]
        shift_input = self.args(hi_index, "OpUConvert")[1]
        _, high_input, shift = self.args(shift_input, "OpShiftRightLogical")
        _require(low_input == high_input and self.constant(shift) == "32", "Z u64 lane split")
        _require(self.args(low_input, "OpUConvert")[1] == index, "Z uses the output index")
        _require(self.info_slot(lo_mask, push, 3) == (1, 0), "Z low mask slot")
        _require(self.info_slot(hi_mask, push, 3) == (1, 1), "Z high mask slot")
        self.probability(probability, push, index)
        [length] = [
            args[3]
            for args in self.defs.values()
            if args[0] == "OpUGreaterThanEqual" and args[2] == index
        ]
        _require(self.info_slot(length, push, 3) == (0, 0), "Z length slot")
        # Return/store branch is covered by the exact binary receipt; this checks
        # the actual guard predicate, separately from any source-text assumption.

    def probability(self, output: str, push: str, index: str) -> None:
        _, import_id, name, real, real_again, square = self.args(output, "OpExtInst")
        _require(self.args(import_id, "OpExtInstImport") == ['"GLSL.std.450"'], "Fma import")
        _require(name == "Fma" and real == real_again, "expected fused square-add")
        _, imag, imag_again = self.args(square, "OpFMul")
        _require(imag == imag_again, "imag square")
        _require(self.value(real, push) == (0, index), "real plane")
        _require(self.value(imag, push) == (1, index), "imag plane")

    def check_results(self, kind: str, push: str) -> None:
        [(ptr, value, *_)] = self.instructions("OpStore")
        plane, index = self.target(ptr, push)
        if kind == "prob":
            _require(plane == 2, "probability store plane")
            self.probability(value, push, index)
        elif kind == "sum":
            _require(plane == 0, "sum store plane")
            _, left, right = self.args(value, "OpFAdd")
            right_plane, right_index = self.value(right, push)
            _, base, stride = self.args(right_index, "OpIAdd")
            _require(
                self.value(left, push) == (0, index) and right_plane == 0 and base == index,
                "in-place disjoint pair",
            )
            _require(self.info_slot(stride, push, 1) == (0, 0), "sum stride slot")
        elif kind == "copy":
            src, source_index = self.value(value, push)
            _require(src == 0 and self.constant(source_index) == "0", "read scalar contribution")
            _require(plane == 1 and self.info_slot(index, push, 2) == (0, 0), "write scalar slot")


def check(kind: str, module: _Module) -> None:
    """Audit one emitted module without relying on numeric SSA IDs."""
    bits = 64 if kind.endswith("_f64") else 32
    kind = kind.removesuffix("_f64")
    push = module.abi(*KERNELS[kind], bits)
    _require(
        (["Float64"] in module.instructions("OpCapability")) == (bits == 64), "precision capability"
    )
    for op, *args in module.defs.values():
        if op == "OpFConvert":
            _require(
                kind == "first" and bits == 64 and module.args(args[0], "OpTypeFloat") == ["64"],
                "unexpected floating-point conversion",
            )
            _, _, positive, negative = module.args(args[1], "OpSelect")
            _require(
                (module.constant(positive), module.constant(negative)) == ("1", "-1"),
                "only an exact parity sign may be converted",
            )
        elif op in {"OpFAdd", "OpFSub", "OpFMul", "OpFNegate"}:
            _require(module.args(args[0], "OpTypeFloat") == [str(bits)], "arithmetic precision")
    if kind == "z":
        module.check_z(push)
    elif kind in {"prob", "sum", "copy"}:
        module.check_results(kind, push)
    elif kind == "pair":
        module.check_pair(push)
    elif kind == "cnot":
        module.check_cnot(push)
    elif kind == "first":
        stores = module.instructions("OpStore")
        _require(
            len(stores) == 4 and all(module.target(ptr, push)[0] == 2 for ptr, *_ in stores),
            "four Pauli output rows",
        )
    elif kind == "next":
        [(ptr, value, *_)] = module.instructions("OpStore")
        _require(module.target(ptr, push)[0] == 0, "in-place Pauli fold")
        leaves = [value]
        for _ in range(3):
            leaves = [child for node in leaves for child in module.args(node, "OpFAdd")[1:]]
        inputs = {module.value(node, push) for node in leaves}
        _require(len(inputs) == 8 and module.target(ptr, push) in inputs, "eight distinct inputs")
    elif kind == "finish_serial":
        _require(
            {module.target(ptr, push)[0] for ptr, *_ in module.instructions("OpStore")} == {0, 1},
            "in-place final fold and result store",
        )


def validated(path: Path) -> _Module:
    """Validate the compiler entrypoint and module before comparing its instructions."""
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", path], check=True)
    text = subprocess.check_output(["spirv-dis", "--raw-id", "--no-color", path], text=True)
    module = _Module(text)
    [(model, _, symbol, *_)] = module.instructions("OpEntryPoint")
    recorded = path.with_suffix(".txt").read_text().splitlines()[-3]
    _require(model == "GLCompute" and symbol == f'"{recorded}"', "compiler entrypoint mismatch")
    return module


def normalized(module: _Module, x: int, y: int) -> list[list[str]]:
    """Remove only compiler name, local dimensions and the flattened workgroup stride."""
    [(entry, mode, *dims)] = module.instructions("OpExecutionMode")
    _require(mode == "LocalSize" and dims == [str(x), str(y), "1"], "unexpected local size")
    guard, *_ = module.instructions("OpBranchConditional")
    _, index, _ = module.args(guard[0], "OpUGreaterThanEqual")
    _, base, _ = module.args(index, "OpIAdd")
    _, _, stride = module.args(base, "OpIMul")
    _require(module.constant(stride) == str(x * y), "incorrect flattened workgroup stride")
    result = []
    for line in module.lines:
        if line[0] == "OpEntryPoint":
            _require(line[2] == entry, "unexpected entrypoint")
            line = [*line[:3], re.sub(r'_[a-f0-9]{8}"$', '"', line[3]), *line[4:]]
        elif line[0] == "OpExecutionMode":
            line = line[:3]
        elif line[0] == stride:
            line = line[:-1]
        result.append(line)
    return result


def main() -> None:
    """Validate all binary SPIR-V modules before the shape audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    args = parser.parse_args()
    for kind in [
        *KERNELS,
        *(f"{k}_f64" for k in ("pair", "cnot", "first", "next", "finish_serial")),
    ]:
        path = args.compiled / f"{kind}.spv"
        module = validated(path)
        check(kind, module)
        if kind.removesuffix("_f64") in {"pair", "cnot", "first", "next"}:
            reference = normalized(module, 64, 1)
            for planes in (1, 2, 4, 8):
                other = validated(args.compiled / f"32x{planes}" / path.name)
                _require(
                    normalized(other, 32, planes) == reference, f"{kind}: changed instructions"
                )
                print(f"{kind}: validated 32x{planes} grid and instruction graph")
        print(f"{kind}: validated Vulkan 1.3 module and audited ABI")


if __name__ == "__main__":
    main()
