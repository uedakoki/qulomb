"""Project only the audited raw host-state readback and numerical expressions."""

import ast
import io
import os
import re
import sys
import tarfile
import tomllib
from hashlib import sha256
from pathlib import Path

from extract_initial_state_handoff import _python, _rust
from extract_initial_state_handoff import lower as check_initial_handoff
from extract_shot_boundary import same_statements


def _check(actual: str, expected: str) -> None:
    if re.sub(r"\s+", "", actual) != re.sub(r"\s+", "", expected):
        raise SystemExit("unsupported host-state numeric source")


def _method(source: str, name: str, argument_start: str = "") -> str:
    # The admitted Rust methods end at their four-space impl-level brace.
    # Each captured body is then compared completely, not searched for a tail.
    (body,) = re.findall(
        rf"(?ms)^    (?:pub\(crate\) )?fn {name}(?:<'py>)?\("
        rf"{re.escape(argument_start)}[^{{]*\{{(.*?)^    }}",
        source,
    )
    return body


def _probability_body_elided(source: str) -> str:
    # Its complete body is parsed by lower(), rather than hidden behind a hash.
    body = _method(source, "probabilities")
    if source.count(body) != 1:
        raise SystemExit("ambiguous host probability body")
    return source.replace(body, "\n", 1)


# Only the two consumed handle names are projected. The surrounding
# fallible reads, validation order, and output handoff are checked exactly.
PLANE_READS = (
    (
        "crates/qulomb-core/src/simulator/metal/execution.rs",
        "run_with_options_and_metrics_inner",
        r"read_buffer\(&execution\.client, execution\.(re|im)_handle\)\?",
    ),
    (
        "crates/qulomb-core/src/simulator/runtime/cuda/execution.rs",
        "readback_statevector",
        r"\.read_one\(buffers\.(real|imag)\.clone\(\)\)",
    ),
)


def _read_planes(root: Path, path: str, name: str, pattern: str) -> tuple[str, str]:
    source = _rust(root, path, (name,))
    reads = re.findall(pattern, source)
    if len(reads) != 2:
        raise SystemExit(f"changed host-state plane reads: {path}:{name}")
    roles = ", ".join("false" if item in {"re", "real"} else "true" for item in reads)

    # Keep every byte except the matched handle fields, including literal text.
    def abstract(match: re.Match[str]) -> str:
        a, b = match.span(1)
        start = match.start()
        return match[0][: a - start] + "AUDITED_PLANE_HANDLE" + match[0][b - start :]

    source = re.sub(pattern, abstract, source)
    return roles, source


PLANE_BODIES = (
    "74845ce5e856c2098bbb70b77ba8553e960509953a80b1df88ca16a9db94ceda",
    "12bdf177676b9bc26271a02aa20e3edbec08e641393c4e930457d889cd9e8379",
)


# Connect the receiving code to the existing input and kernel obligations.
# These are named source checks at the boundary, not a Rust interpreter.
HOST_HANDOFF = (
    (
        "crates/qulomb-core/src/simulator/cpu/execution.rs",
        "run_with_options run_unfused_with_options execute_plan",
        "1f3fa71af60c710d231c9ca6743fcecd90cc54de74798670cec4eb1fae03760a",
    ),
    (
        "crates/qulomb-core/src/simulator/plan.rs",
        "materialize",
        "c97cca078fe435ab387cf1586f4201c3b5fe1553ac91a3dae5fa7ea9d8f0a8f9",
    ),
    (
        "crates/qulomb-core/src/statevector.rs",
        "parts parts_mut try_copy_vec try_from_validated_f32_parts try_from_validated_f64_parts",
        "41a8a5757915438582187aea08e6d9a557670da2b710568628977e16c36da7c7",
    ),
    (
        "crates/qulomb-core/src/simulator/metal/execution.rs",
        "run_with_options_and_metrics run_unfused_with_options_and_metrics "
        "execute_to_device_with_fusion execute_to_device_with_fusion_and_extra "
        "execute_plan_to_device execute_plan_to_device_with_lifecycle "
        "execute_plan_to_device_with_lifecycle_and_allocation",
        "9502354d48b02cdcd51ecfb4f96c4ee5a71a57a9bb28a4508e56ca54833d5cae",
    ),
    (
        "crates/qulomb-core/src/simulator/metal/readback.rs",
        "checked_readback",
        "75e2e645f3a2fa80b538e115670d76ccceb41234873c190a4f7b42061b0b37c9",
    ),
    (
        "crates/qulomb-core/src/simulator/metal/device.rs",
        "sync_client",
        "97f0ff8668d2d9bfefaceda5bca669c7f2cd5af5ad2638083b32e67705418f94",
    ),
    (
        "crates/qulomb-core/src/simulator/metal/resource.rs",
        "read_buffer",
        "831ece9a88623d6a2e20011aa9bae2bc4be75b033e1dc294e61dd0a44c8f62f6",
    ),
    (
        "crates/qulomb-core/src/simulator/dispatch.rs",
        "run_cuda_f32 run_cuda run_vulkan",
        "44d126a62844d66aafebd239047ec697e36da5180a61afcf936ba53547460e6d",
    ),
    (
        "crates/qulomb-core/src/simulator/runtime.rs",
        "run_cuda_f32",
        "cd807a86399bf8739cbacbac6141a5db8d95300517e7d28e53c609a7f922b396",
    ),
    (
        "crates/qulomb-core/src/simulator/runtime/cuda/execution.rs",
        "run_f32 readback_state from_readback decode_f32_readback validate_normalized "
        "validate_components completed observed_statevector components execute_to_device "
        "sync_client",
        "a4717acb6f04e61a1bbb16dc68311d6ff13f300d7c9e072cc43bca443a386363",
    ),
    (
        "crates/qulomb-python/src/simulator.rs",
        "run_unfused",
        "2dae2765145065e0e327556ae9975cfa610db8e3f0ce51918e4e75a96a7ccd8c",
    ),
    (
        "crates/qulomb-python/src/simulator/request.rs",
        "parse_device as_borrowed",
        "d5b6d705b876dfb5fef092dbffa767403af95d38cb68511a5f41121904205fba",
    ),
    (
        "crates/qulomb-python/src/simulator/core.rs",
        "run_statevector",
        "1ee4364a95fa055418ca6711d24fd55545cd51b1e724ab7be8a7db8949bfd706",
    ),
    (
        "crates/qulomb-python/src/simulator/result.rs",
        "statevector",
        "9ea50f03664b09845bb53d544b95c9f70c020e782aa94b8f9ee8647d0b55ef68",
    ),
    (
        "crates/qulomb-python/src/statevector.rs",
        "try_reserve_complex",
        "3c6a9e188b013f216704bed708f2f73feea266058faf25af7f7f8c70a4fc9dbf",
    ),
    (
        "crates/qulomb-python/src/error.rs",
        "to_py_err attach_py_error_metadata",
        "ba940ea1fc559cd692a061b53b6fdfca59da58285f1a1946664774d82683b9b1",
    ),
    (
        "crates/qulomb-core/src/simulator/runtime/cuda/resource.rs",
        "initialize_from_parts",
        "39baf93639f94c637409257589a29c6a8feb2d2ff32ecb47e2fa5fef6ddd23d7",
    ),
)


# These source contracts are versioned, not a model of their internals.
HOST_DEPENDENCIES = {
    "cubecl-cuda": ("0.11.4", "1d55b98f35f8e9fe6ec8a9b870100fb841a995b866ea3ca1a750d05c96fafc06"),
    "cubecl-metal": ("0.11.4", "888e4a690a66a484e8fec9e61598b0af1c44a6af20fed64d7c8fd4e628843d64"),
    "cubecl-runtime": (
        "0.11.4",
        "cc18c95e3b851f50f807c40056e02b70d46773ca478b97ae4e93516d97cf9933",
    ),
    "cubecl-server": ("0.11.4", "c8494d0b834cd9319ea0b0a6c756f7b163ad94a096d964cb91b9d1e0757b3295"),
    "ndarray": ("0.16.1", "882ed72dce9365842bf196bdeedf5055305f11fc8c03dee7bb0194a6cad34841"),
    "numpy": ("0.30.0", "aa0b9111761885449e894981fa8051dcf69e0bd114aecbd4bcdd830b6be4ed92"),
    "pyo3": ("0.30.1", "229ca13b8a15bb0d1487b81ab975bfcd97513416499a8312011b6036e42e0de4"),
    "pyo3-macros": (
        "0.30.1",
        "c46d2e5862c7bb8207e3b639f713dda3c499933444784154c11d013c5a691b60",
    ),
    "pyo3-macros-backend": (
        "0.30.1",
        "38b89f066f2ae72a2aef52d1537ca2fcd104440ebfadee06e97aa90738a25b9b",
    ),
}


# Bind immediate public owner, return, and imported error constructors.
# Generated code/extension ABI and external NumPy retain their own premises.
OWNER_EXPOSURE = {
    "crates/qulomb-core/src/error.rs": (
        "666f3c802a451a44f00158131e1ac49a02e64cbdea4f78723cfcb4d2d95082a9"
    ),
    "crates/qulomb-core/src/lib.rs": (
        "1712a01124a8404bda8ee548964b2199fcc01863d1efad666e4b60a025645ab0"
    ),
    "crates/qulomb-python/src/error.rs": (
        "ef73df5775508f3fe507655aaaa7adaba640d8f09e532d12a01f5a6b5cb29aeb"
    ),
    "crates/qulomb-python/src/lib.rs": (
        "b6a8054b4c64a3ac19ec2c52351662ffdc55262956f4b65bdc22aa51ce0081f3"
    ),
    "crates/qulomb-python/src/simulator.rs": (
        "483e0f606876b8186fd43929234a6979e9f7cfcc2ae0abd629351faf4c8381e1"
    ),
    "crates/qulomb-python/src/simulator/core.rs": (
        "51e40f6558edceaf4c973a6f415dd6103f49b2b46cf8fa1369f9c8bf21a7e0a9"
    ),
    "crates/qulomb-python/src/simulator/result.rs": (
        "42dc72121ec5d69a0c53681b8e2f498cf348068b2d98b8ad8ca6921280756594"
    ),
    "crates/qulomb-python/src/statevector.rs": (
        "77489f0cad00bdc16ee07e6f62c3b552ffd09191bb5bac9839e31707bd419fc1"
    ),
    "python/qulomb/__init__.py": (
        "c1e1043ce8deb7d01a7920a55393a4bb5ed6f813a5d27dec9307f48fc74caffd"
    ),
    "python/qulomb/errors.py": ("160705d6677a19d3b2a9e5ab0001470d9b98e38a9027b139f0669e76c8f5494c"),
    "python/qulomb/simulator.py": (
        "8586750f4edb96789a81f8bc2c19ba7e2b6cadf53771b046b34bcda6b22c9c01"
    ),
    "python/qulomb_quri/__init__.py": (
        "46192106351e955f45f22c25c611f1fe8ffb1c138e0ffd7c422ea5aa73780887"
    ),
    "python/qulomb_quri/state.py": (
        "def4eb66fe1fd95b80e8bdae7b876f1d8e8aa1ebed67eece47a1a29a8993d29a"
    ),
}


def _check_owner_exposure(root: Path, *, project_probability: bool = False) -> None:
    for path, expected in OWNER_EXPOSURE.items():
        source = (root / path).read_bytes()
        if project_probability and path == "crates/qulomb-python/src/statevector.rs":
            source = _probability_body_elided(source.decode()).encode()
            expected = "d89335c19cae95e3d587f001575eb73b801a70207617603869eaf048b54bc39f"
        if sha256(source).hexdigest() != expected:
            raise SystemExit(f"changed active host-state owner binding: {path}")


def _check_bindings(root: Path) -> None:
    for path, fragments in (
        (
            "crates/qulomb-python/src/simulator.rs",
            (
                "mod request;",
                "mod result;",
                "core as core_bridge",
                "request as request_bridge",
                "result as result_bridge",
            ),
        ),
        (
            "crates/qulomb-core/src/simulator/cpu.rs",
            (
                "pub use execution::{run,run_no_readback_with_options,"
                "run_unfused_with_options,run_with_options,};",
            ),
        ),
        (
            "crates/qulomb-core/src/simulator/metal.rs",
            (
                "pub use execution::{run,run_no_readback_with_options,run_unfused_with_options,"
                "run_unfused_with_options_and_metrics,run_with_metrics,run_with_options,"
                "run_with_options_and_metrics,};",
            ),
        ),
        (
            "crates/qulomb-core/src/simulator/mod.rs",
            (
                '#[cfg(feature="cuda")]pub use dispatch::{cuda_probabilities,'
                "prepare_cuda,run_cuda};",
                '#[cfg(feature="vulkan")]pub use dispatch::{prepare_vulkan,run_vulkan,'
                "run_vulkan_shots,vulkan_probabilities};",
                '#[cfg(feature="cuda")]pub use dispatch::{cuda_probabilities_f32,'
                "cuda_target_os_supported,prepare_cuda_f32,run_cuda_f32,};",
            ),
        ),
    ):
        source = (root / path).read_text(encoding="utf-8")
        compact = re.sub(r"\s+", "", source)
        if any(compact.count(re.sub(r"\s+", "", binding)) != 1 for binding in fragments):
            raise SystemExit(f"changed host-state route binding: {path}")


# Extra joins not covered by the input/host materialization snapshots above.
# Keep literal text intact: Rust formats the native cause independently of
# the Python error message, and the requested byte count survives both.
PUBLICATION = {
    "crates/qulomb-python/src/error.rs": ("category_for_core_code", "public_error_message"),
    "crates/qulomb-core/src/error.rs": ("code",),
}
PUBLICATION_EXPECTED = {
    "crates/qulomb-python/src/error.rs": (
        "cacc78f1bfc118f9f4c941517d42f79781913e3169867cca31ec9ab8d840da50"
    ),
    "crates/qulomb-core/src/error.rs": (
        "855195dcb4f0826a35c451add62ee99e8f2734169bc514d88e34ff2b482c3d6e"
    ),
}


def check_publication(root: Path) -> str:
    """Bind the staged outcome projection to the public CPU result route."""
    for path, names in PUBLICATION.items():
        if sha256(_rust(root, path, names).encode()).hexdigest() != PUBLICATION_EXPECTED[path]:
            raise SystemExit(f"changed raw result diagnostic: {path}")
    core = (root / "crates/qulomb-core/src/error.rs").read_text(encoding="utf-8")
    code = core.split("impl CoreErrorCode {\n", 1)[1].split("\n}", 1)[0]
    if sha256(code.encode()).hexdigest() != (
        "60cb8fe0424b5bd0cfc498c3be0a3405f751f7b9d8cfbdee00056c1253cc6556"
    ):
        raise SystemExit("changed raw result error code")
    translation = _python(root, "python/qulomb/_error_translation.py", ())
    if (
        sha256(translation.encode()).hexdigest()
        != "52f51cf3847482827283bfda1d086ee3f2e58d8299e84cd26b51a1c45963877a"
    ):
        raise SystemExit("changed raw public error translation")
    for path, names in (
        (
            "python/qulomb/simulator.py",
            (
                (1, "statevector", "StateVector", None),
                (1, "_native", "NativeSimulator", None),
                (
                    1,
                    "_error_translation",
                    "raise_public_native_error",
                    "_raise_public_native_error",
                ),
            ),
        ),
        ("python/qulomb/__init__.py", ((1, "simulator", "Simulator", None),)),
    ):
        module = ast.parse((root / path).read_text(encoding="utf-8"))
        for expected in names:
            symbol = expected[3] or expected[2]
            matches = [
                (node.level, node.module, alias.name, alias.asname)
                if isinstance(node, ast.ImportFrom) and node in module.body
                else None
                for node in ast.walk(module)
                if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in node.names
                if (alias.asname or alias.name.split(".")[0]) in {symbol, "*"}
            ]
            rebound = any(
                (
                    isinstance(node, ast.Name)
                    and isinstance(node.ctx, (ast.Store, ast.Del))
                    and node.id == symbol
                )
                or (
                    isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name == symbol
                )
                for node in ast.walk(module)
            )
            if rebound or matches != [expected]:
                raise SystemExit(f"changed native/public result binding: {path}:{symbol}")
    # A retained re-export can be cfg-disabled while a different active
    # translator replaces it. Admit the whole actual bridge.
    binding = (root / "crates/qulomb-python/src/simulator/error.rs").read_bytes()
    if sha256(binding).hexdigest() != (
        "43801a50c5c4cd46d72e915e7b85a5839e536b5d778915d9087ae4788d0aac27"
    ):
        raise SystemExit("changed raw result bridge translator")
    native = (root / "crates/qulomb-python/src/simulator.rs").read_text(encoding="utf-8")
    if native.count("mod error;") != 1 or native.count("error::to_py_err,") != 1:
        raise SystemExit("changed raw result bridge translator import")
    if (
        native.count(
            "#[pyclass(frozen)]\npub(crate) struct NativeSimulator {\n"
            "    device: Device,\n    precision: Precision,\n}"
        )
        != 1
    ):
        raise SystemExit("changed raw simulator ownership storage")
    return """namespace RawPublication
-- Input validation, CPU execution and host reserve are separate outcomes.
-- Abstraction of checked run/and_then, reserve/? and public wrapper success:
-- external exception and memory behavior are explicit premises of these stages.
def sourcePublish (input : Except E U) (run : U → Except E (Prod (List A) (List A)))
    (reserve : Nat → Except E Unit) (width : Nat) (translate : E → F) :
    Except F (List (Prod A A)) :=
  match input with
  | .error error => .error (translate error)
  | .ok request =>
    match run request with
    | .error error => .error (translate error)
    | .ok (real, imag) =>
      match reserve (real.length * width) with
      | .error error => .error (translate error)
      | .ok () => .ok (HostStateNumbers.sourceAmp real imag)
end RawPublication
"""


def _check_dependencies(root: Path) -> None:
    packages = tomllib.loads((root / "Cargo.lock").read_text(encoding="utf-8"))["package"]
    actual = {
        package["name"]: (package["version"], package.get("checksum"))
        for package in packages
        if package["name"] in HOST_DEPENDENCIES
    }
    py = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))["package"]
    if actual != HOST_DEPENDENCIES or [p["version"] for p in py if p["name"] == "numpy"] != [
        "2.5.5"
    ]:
        raise SystemExit("changed host-state dependency contracts")


def _check_native_return_build(root: Path) -> None:
    manifest = tomllib.loads((root / "crates/qulomb-python/Cargo.toml").read_text(encoding="utf-8"))
    if manifest["dependencies"]["pyo3"] != {
        "version": "0.30.1",
        "features": ["extension-module"],
    }:
        raise SystemExit("changed PyO3 extension return configuration")


# Optional, offline attestation of the upstream source edge. Ordinary Lean
# checks also run on a source-only checkout; they do not imply this ran.
PYO3_RETURN = {
    "pyo3-macros": {
        "src/lib.rs": (
            "build_py_class(&mut ast, args, methods_type)",
            "build_py_methods(&mut ast, methods_type)",
        ),
    },
    "pyo3-macros-backend": {
        "src/method.rs": (
            "let return_conversion = quotes::wrap_into_ptr(ret_ident.to_token_stream(), ctx);",
            "let #ret_ident = function(#(#args),*);\n                        #return_conversion",
        ),
        "src/quotes.rs": ("converter(&#obj).wrap_into_ptr(#py, #obj)",),
        "src/pyclass.rs": (
            "if attr.options.extends.is_none()",
            "#pyo3_path::Bound::new(py, self)",
        ),
    },
    "pyo3": {
        "src/impl_/wrap.rs": (
            "obj.map_err(PyErr::from)\n"
            "            .and_then(|obj| obj.into_bound_py_any(py))\n"
            "            .map(Bound::into_ptr)",
        ),
        "src/conversion.rs": (
            "match self.into_pyobject(py)",
            "Ok(obj) => Ok(obj.into_any().into_bound())",
            "Err(err) => Err(err.into())",
        ),
        "src/instance.rs": ("value.into().create_class_object(py)",),
        "src/internal/pyclass_init.rs": (
            "if obj.is_null() {\n                Err(PyErr::fetch(py))",
        ),
        "src/pyclass_init.rs": (
            "self.super_init.into_new_object(py, target_type)?",
            "PyClassObjectContents::new(self.init)",
            "(*contents).write(new_contents)",
        ),
        "src/impl_/trampoline.rs": (
            "Ok(value) => return value,\n        Err(py_err) => py_err,",
            "py_err.restore(py);\n    R::ERR_VALUE",
        ),
    },
}


def _check_native_return_archives(cache: Path) -> None:
    for crate, members in PYO3_RETURN.items():
        version, checksum = HOST_DEPENDENCIES[crate]
        distribution = f"{crate}-{version}"
        data = (cache / f"{distribution}.crate").read_bytes()
        if sha256(data).hexdigest() != checksum:
            raise SystemExit(f"changed locked return archive: {distribution}")
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for path, fragments in members.items():
                member = archive.extractfile(f"{distribution}/{path}")
                if member is None:
                    raise SystemExit(f"missing return source: {distribution}/{path}")
                with member:
                    source = member.read().decode()
                if not all(fragment in source for fragment in fragments):
                    raise SystemExit(f"changed return source: {distribution}/{path}")


def check_materialization(root: Path) -> str:
    """Bind the public raw host result to the audited producers and plane reads."""
    # Reuse the audited public Simulator.run, native entry, and input guards.
    check_initial_handoff(root)
    _check_bindings(root)
    _check_dependencies(root)
    for path, names, expected in HOST_HANDOFF:
        body = _rust(root, path, tuple(names.split()))
        if sha256(body.encode()).hexdigest() != expected:
            raise SystemExit(f"changed host-state materialization: {path} ({names})")
    roles = []
    for (path, name, pattern), expected in zip(PLANE_READS, PLANE_BODIES, strict=True):
        order, source = _read_planes(root, path, name, pattern)
        if sha256(source.encode()).hexdigest() != expected:
            raise SystemExit(f"changed host-state plane handoff: {path}:{name}")
        roles.append(order)
    metal, cuda = roles
    return f"""namespace HostStateNumbers
def sourceMetalPlanes : List Bool := [{metal}]
def sourceCudaPlanes : List Bool := [{cuda}]
end HostStateNumbers
"""


def lower(rust: str, python: str, *, project_probability: bool = False) -> str:
    """Recognize raw copy/zip, typed probability collection and the widened norm."""
    if sha256(python.encode()).hexdigest() != (
        "ab9b3a464d5468bc9133f78c9f641cf11cb6f10eb6f54bc4a83265adfeed716e"
    ):
        raise SystemExit("public StateVector wrapper source changed")
    (cls,) = [
        f for f in ast.parse(python).body if isinstance(f, ast.ClassDef) and f.name == "StateVector"
    ]
    for name in ("to_numpy", "to_numpy_view", "probabilities", "norm"):
        (fn,) = [f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == name]
        call = f"self._native.{name}()"
        if name == "norm":
            call = f"float({call})"
        if (
            not ast.get_docstring(fn)
            or fn.decorator_list
            or ast.unparse(fn.args) != "self"
            or not same_statements(fn.body[1:], ast.parse(f"return {call}").body)
        ):
            raise SystemExit(f"unexpected public StateVector wrapper: {name}")
    # Snapshot the entire exposed impl to rule out new writers on the owned
    # Array1. Existing reusable output is still an independent copy.
    (exposure,) = re.findall("(?ms)^#\\[pymethods\\]\\nimpl NativeStateVector \\{(.*?)^\\}", rust)
    # Only the ordinary host-number gate can admit the projection, before its
    # typed consumer checks order. Other callers retain the exact guard.
    expected = "aaf513e3c5bab5d5c20587bad096cb128c095bd6990dec54871e1cda95469abb"
    if project_probability:
        exposure = _probability_body_elided(exposure)
        expected = "dbe7d676bf2df167cec1e232084533fa0b9098215a7f395e5c2ca91ae74ddcb4"
    if sha256(exposure.encode()).hexdigest() != expected:
        raise SystemExit("changed native StateVector storage exposure")
    _check(
        _method(rust, "try_new"),
        """
Ok(Self {
    device,
    storage: HostStateVector::try_from_statevector(state)?,
    host_device_transfer_seconds,
    kernel_dispatch_count,
})
""",
    )
    _check(
        _method(rust, "try_from_statevector"),
        "match state.parts() {"
        + "".join(
            f"""StateVectorParts::{tag} {{ re, im }} => {{
                let mut values = try_reserve_complex::<num_complex::Complex{bits}>(re.len())?;
                values.extend(
                    re.iter().zip(im)
                        .map(|(re, im)| num_complex::Complex{bits}::new(*re, *im)),
                );
                Ok(Self::{tag}(Array1::from_vec(values)))
            }}"""
            for tag, bits in (("F32", 32), ("F64", 64))
        )
        + "}",
    )
    (storage,) = re.findall(r"(?ms)^enum HostStateVector \{(.*?)^}", rust)
    _check(storage, "F32(Array1<num_complex::Complex32>), F64(Array1<num_complex::Complex64>),")
    _check(
        _method(rust, "to_numpy", "&self, py: Python<'py>) -> Bound<'py, PyAny>"),
        "match &self.storage {"
        + "".join(
            f"HostStateVector::{tag}(values) => values.to_pyarray(py).into_any(),"
            for tag in ("F32", "F64")
        )
        + "}",
    )
    _check(
        "\n".join(
            line
            for line in _method(
                rust, "to_numpy_view", "this: Bound<'py, Self>) -> Bound<'py, PyAny>"
            ).splitlines()
            if not line.lstrip().startswith("//")
        ),
        "let this_ref = this.borrow(); match &this_ref.storage {"
        + "".join(
            f"""HostStateVector::{tag}(values) => {{
                let array = unsafe {{
                    PyArray1::borrow_from_array(values, this.clone().into_any())
                }};
                array.readwrite().make_nonwriteable();
                array.into_any()
            }}"""
            for tag in ("F32", "F64")
        )
        + "}",
    )
    # Classify both iterators independently. The reversed, same-shape route
    # projects to Lean and must be refused by the public ordering proof.
    probabilities = _method(rust, "probabilities")
    order = {}
    for tag in ("F32", "F64"):
        match = re.search(
            rf"HostStateVector::{tag}\(amplitudes\)=>py\.detach\(\|\|\{{amplitudes\.iter\(\)(\.rev\(\))?",
            re.sub(r"\s+", "", probabilities),
        )
        if match is None:
            raise SystemExit(f"unsupported host probability iterator: {tag}")
        order[tag] = "true" if match[1] else "false"
    _check(
        probabilities,
        "match &self.storage {"
        + "".join(
            f"""HostStateVector::{tag}(amplitudes) => py.detach(|| {{
                amplitudes.iter(){".rev()" if order[tag] == "true" else ""}
                    .map(|value| value.re * value.re + value.im * value.im)
                    .collect::<Vec<_>>()
            }}).into_pyarray(py).into_any(),"""
            for tag in ("F32", "F64")
        )
        + "}",
    )
    _check(
        _method(rust, "norm", "&self)"),
        """
let mut norm = CompensatedSum::default();
match self {
    Self::F32(amplitudes) => {
        for value in amplitudes {
            let re = f64::from(value.re);
            let im = f64::from(value.im);
            norm.add(re * re + im * im);
        }
    }
    Self::F64(amplitudes) => {
        for value in amplitudes {
            norm.add(value.re * value.re + value.im * value.im);
        }
    }
}
norm.finish()
""",
    )
    _check(
        _method(rust, "norm", "&self,"),
        "py.detach(|| self.storage.norm())",
    )
    default_sum = re.search(r"(?ms)^#\[derive\(Default\)\]\nstruct CompensatedSum \{(.*?)^}", rust)
    if default_sum is None:
        raise SystemExit("unsupported compensated norm initialization")
    _check(default_sum[1], "sum: f64, correction: f64,")
    _check(
        _method(rust, "add"),
        """
let next = self.sum + value;
if self.sum.abs() >= value.abs() {
    self.correction += (self.sum - next) + value;
} else {
    self.correction += (value - next) + self.sum;
}
self.sum = next;
""",
    )
    endings = {
        "self.sum+self.correction": "_round (state.1 + state.2)",
        "self.sum": "state.1",
    }
    finish = endings.get(re.sub(r"\s+", "", _method(rust, "finish")))
    if finish is None:
        raise SystemExit("unsupported compensated norm finish")
    return f"""namespace HostStateNumbers
def sourceAmp (real imag : List A) : List (Prod A A) := real.zipWith Prod.mk imag
def sourceProbability (round : Rat → Rat) (amp : Prod Rat Rat) : Rat :=
  round (round (amp.1 * amp.1) + round (amp.2 * amp.2))
-- F32's exact widening is a representability premise of this Rat model.
-- F64 has no conversion. The local probability term then uses round64.
def sourceNormStep (round : Rat → Rat) (state : Prod Rat Rat) (larger : Bool) (x : Rat) :
    Prod Rat Rat :=
  let next := round (state.1 + x)
  let gap := if larger then round (round (state.1 - next) + x)
    else round (round (x - next) + state.1)
  (next, round (state.2 + gap))
def sourceFinish (_round : Rat → Rat) (state : Prod Rat Rat) : Rat :=
  {finish}

-- false selects the f32 storage arm, true selects f64. The immutable
-- storage receiver is the same _native checked for both public methods.
def sourcePublicProbability (f64 : Bool) (round : Rat → Rat)
    (xs : List (Prod Rat Rat)) : List Rat :=
  let reverse := if f64 then {order["F64"]} else {order["F32"]}
  (if reverse then xs.reverse else xs).map (sourceProbability round)

def sourcePublicNorm (round : Rat → Rat) (xs : List (Prod Rat Rat)) : Rat :=
  sourceFinish round (xs.foldl (fun state amp =>
    let x := sourceProbability round amp
    let mag := fun n : Rat => if n < 0 then -n else n
    sourceNormStep round state (decide (mag state.1 >= mag x)) x) (0, 0))
end HostStateNumbers"""


# Emitted only after the normal host route checks the exact Rust construction,
# fresh-wrapper argument and same storage/base receiver in both native arms.
# Allocation, release, ABI and foreign buffer effects are explicit callbacks.
_NATIVE_OWNER_PROJECTION = """namespace HostStateNumbers
def sourceReadonlyView (owned : Owner → A) (attach : A → Owner → V)
    (readonly : V → V) (receiver : Owner) : V :=
  readonly (attach (owned receiver) receiver)

-- Project the public wrapper to the exact _native member. Boxing and wrapper
-- construction can both fail, even after the Rust result has succeeded.
def sourceReturnedNative (box : A → Except E Owner)
    (wrap : Owner → Except E Unit) (result : Except E A) : Except E Owner := do
  let state ← result
  let native ← box state
  wrap native
  pure native

-- The authentic PyO3 Result converter calls IntoPyObject only on Ok.
-- Some payload records the argument moved into the conversion; this is a
-- logical event, not a claim about the interpreter's physical allocator.
def sourcePyO3Return (box : A → Except E Owner) (raw : Except E A) :
    Prod (Option A) (Except E Owner) :=
  match raw with
  | .error error => (none, .error error)
  | .ok payload => (some payload, box payload)
end HostStateNumbers
"""

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    # Only this recipe consumes the typed ordering obligation.
    project_probability = sys.argv[1:] == ["--public-observations"]
    _check_owner_exposure(root, project_probability=project_probability)
    _check_native_return_build(root)
    materialization = check_materialization(root)
    publication = check_publication(root)
    if cache := os.environ.get("QULOMB_PYO3_RETURN_ARCHIVES"):
        _check_native_return_archives(Path(cache))
        print("Verified locked PyO3 return sources from three offline archives", file=sys.stderr)
    print(materialization, end="")
    print(
        lower(
            (root / "crates/qulomb-python/src/statevector.rs").read_text(),
            (root / "python/qulomb/statevector.py").read_text(),
            project_probability=project_probability,
        )
    )

    print(publication)
    print(_NATIVE_OWNER_PROJECTION)
