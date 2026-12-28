#!/usr/bin/env bash
# Mount only wheels and a small consumer harness; no checkout or Nix runtime.
set -euo pipefail
case "${TARGET:?}" in
    linux-cp312) abi=cp312-cp312 ;;
    linux-cp313) abi=cp313-cp313 ;;
    *) echo 'Unsupported target' >&2; exit 2 ;;
esac
bundle=$(mktemp -d)
trap 'rm -rf "$bundle"' EXIT
mkdir -p "$bundle/scripts/ci" "$bundle/tools/dependencies" "$bundle/examples" "$bundle/built" "$bundle/validated"
cp scripts/ci/release.py scripts/ci/candidate_check.py "$bundle/scripts/ci/"
cp tools/dependencies/wheel_smoke.py tools/dependencies/wheel_privacy.py "$bundle/tools/dependencies/"
cp examples/quri_estimator_helpers.py examples/quri_density_matrix.py "$bundle/examples/"
cp LICENSE NOTICE THIRD_PARTY_NOTICES.txt "$bundle/"
cp built/*.whl built/toolchain.json "$bundle/built/"
for baseline in 2.28 2.34; do
    case "$baseline" in
        2.28) image=quay.io/pypa/manylinux_2_28_x86_64@sha256:39df0042d5cc900b085aa25a0659368b42a0006c54c474299b785b44c1b4ff82 ;;
        2.34) image=quay.io/pypa/manylinux_2_34_x86_64@sha256:e4ca528d41ab66b3654110295d7a2c7bfa599ddbb6efb269ec21f7f73b88f1b6 ;;
    esac
    mkdir "$bundle/result-$baseline"
    docker run --rm -i --platform linux/amd64 --user "$(id -u):$(id -g)" \
        --cpus 4 --memory 6g --pids-limit 512 --cap-drop ALL --security-opt no-new-privileges \
        --env SOURCE_SHA --env EXPECTED_VERSION --env CANDIDATE_ID --env CANDIDATE_MATRIX \
        --env GITHUB_REPOSITORY --env RELEASE_REPOSITORY --env GITHUB_RUN_ID --env GITHUB_RUN_ATTEMPT \
        --env GITHUB_REF --env TARGET --env "CONSUMER_GLIBC=glibc-$baseline" \
        --mount "type=bind,src=$bundle,dst=/checks,readonly" \
        --mount "type=bind,src=$bundle/result-$baseline,dst=/checks/validated" \
        --workdir /checks "$image" /bin/bash -euo pipefail -s -- "$abi" <<'CONSUME'
abi=$1
export HOME=/tmp/home
mkdir "$HOME"
python=/opt/python/$abi/bin/python
"$python" -m venv /tmp/tools
/tmp/tools/bin/python -m pip install --only-binary=:all: uv==0.11.14 ty==0.0.36
export PATH=/tmp/tools/bin:/usr/local/bin:/usr/bin:/bin
test ! -e /nix
test ! -e /absent-source
env -u LD_LIBRARY_PATH -u LD_PRELOAD "$python" -m scripts.ci.candidate_check
CONSUME
done
# ELF inspection is separate from clean-consumer execution, using the builder
# image's existing auditwheel. A non-system runtime or RPATH blocks freezing.
docker run --rm -i --platform linux/amd64 --cap-drop ALL --security-opt no-new-privileges \
    --mount "type=bind,src=$bundle/built,dst=/wheels,readonly" \
    quay.io/pypa/manylinux_2_28_x86_64@sha256:39df0042d5cc900b085aa25a0659368b42a0006c54c474299b785b44c1b4ff82 \
    /bin/bash -euo pipefail -s <<'INSPECT'
auditwheel show --json /wheels/*.whl > /tmp/abi.json
cat /tmp/abi.json
mkdir /tmp/elf
/opt/python/cp313-cp313/bin/python - <<'PY'
import json, pathlib, zipfile
wheel, = pathlib.Path('/wheels').glob('*.whl')
abi = json.loads(pathlib.Path('/tmp/abi.json').read_text())
if (abi['wheel'] != wheel.name or abi['overall_tag'] != 'manylinux_2_28_x86_64'
        or abi['unsupported_isa'] or abi['external_libs']):
    raise ValueError('wheel is incompatible with the manylinux baseline')
with zipfile.ZipFile(wheel) as archive:
    name, = [n for n in archive.namelist() if n.startswith('qulomb/_native') and n.endswith('.so')]
    pathlib.Path('/tmp/elf/native.so').write_bytes(archive.read(name))
PY
readelf --version-info /tmp/elf/native.so
readelf --dynamic /tmp/elf/native.so > /tmp/dynamic
cat /tmp/dynamic
if grep -E 'RPATH|RUNPATH|libcuda|libvulkan|libnvrtc|libpython' /tmp/dynamic; then exit 1; fi
readelf --version-info /tmp/elf/native.so | /opt/python/cp313-cp313/bin/python -c \
    'import re,sys; versions=re.findall(r"GLIBC_(\d+)\.(\d+)",sys.stdin.read()); assert versions and all(tuple(map(int,v)) <= (2,28) for v in versions)'
/opt/python/cp313-cp313/bin/python - <<'PY'
import pathlib, re
needed = set(re.findall(r'\(NEEDED\).*\[([^]]+)\]', pathlib.Path('/tmp/dynamic').read_text()))
allowed = {'libc.so.6', 'libm.so.6', 'libpthread.so.0', 'libdl.so.2', 'librt.so.1',
           'libgcc_s.so.1', 'libstdc++.so.6', 'ld-linux-x86-64.so.2'}
if not needed or needed - allowed:
    raise ValueError(f'unexpected ELF runtime dependencies: {needed - allowed}')
PY
INSPECT
mkdir validated
cp "$bundle/result-2.28/"*.whl validated/
python3 - "$bundle" <<'PY'
import json, pathlib, sys
bundle = pathlib.Path(sys.argv[1])
first, = (bundle/'result-2.28').glob('*.json')
second, = (bundle/'result-2.34').glob('*.json')
a, b = json.loads(first.read_text()), json.loads(second.read_text())
if a['identity'] != b['identity'] or a['wheel'] != b['wheel']:
    raise ValueError('consumer identity or bytes differ')
a['checks'] += ['glibc-2.34', 'elf']
a['resolved_dependencies'] = {'glibc-2.28': a['resolved_dependencies'], 'glibc-2.34': b['resolved_dependencies']}
(pathlib.Path('validated')/first.name).write_text(json.dumps(a, sort_keys=True, indent=2)+'\n')
PY
