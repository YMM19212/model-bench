#!/usr/bin/env bash
# Build from verified local inputs only. fetch.py is the sole network step.
set -euo pipefail
cd "$(dirname "$0")/.."
variant=${1:-lite}
arch=${2:-amd64}
case "$variant" in lite|full) ;; *) echo "请选择 lite 或 full" >&2; exit 2 ;; esac
case "$arch" in amd64|arm64) ;; *) echo "请选择 amd64 或 arm64" >&2; exit 2 ;; esac
python=${PYTHON:-.venv/bin/python}
version=$("$python" -c 'from modelbench import __version__; print(__version__)')
"$python" packaging/fetch.py "$arch"
image=model-bench:$version-$variant-$arch
docker build --platform "linux/$arch" --network none --pull=false --provenance=false \
    --build-arg "VARIANT=$variant" -t "$image" -t "model-bench:$variant" .
docker run --network none --platform "linux/$arch" --pull=never --rm "$image" --version
if [[ $variant == full ]]; then
    docker run --network none --platform "linux/$arch" --pull=never --rm --entrypoint python "$image" -m pip check
fi
package=model-bench-$version-$variant-linux-$arch
mkdir -p dist
stage=$(mktemp -d "$PWD/local/docker/package.XXXXXX")
trap 'rm -rf "$stage"' EXIT
out=$stage/$package
mkdir "$out"
cp packaging/{install.sh,uninstall.sh,model-bench,default.yaml,README.md} "$out/"
if [[ -d local/qwen4 ]]; then
    mkdir "$out/qwen4"
    cp local/qwen4/{config.json,tokenizer_config.json,tiktoken.model,encoding_qwen4.py,tokenization_qwen4.py,LICENSE,README-tokenizer.md} "$out/qwen4/"
else
    echo "未发现 local/qwen4，离线包需另配分词器" >&2
fi
printf '%s %s %s\n' "$variant" "$arch" "$version" > "$out/release.txt"
docker save "$image" | gzip -1 > "$out/image.tar.gz"
"$python" - "$out" <<'PY'
from pathlib import Path
import hashlib, sys, tarfile
p = Path(sys.argv[1])
def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
files = sorted(f for f in p.rglob('*') if f.is_file())
(p/'SHA256SUMS').write_text(''.join(f'{digest(f)}  {f.relative_to(p)}\n' for f in files))
archive = Path('dist') / (p.name + '.tar')
with tarfile.open(p.parent/archive.name, 'w') as tar:
    tar.add(p, arcname=p.name)
(p.parent/archive.name).replace(archive)
archive.with_suffix('.tar.sha256').write_text(f'{digest(archive)}  {archive.name}\n')
print(archive, archive.stat().st_size, 'bytes')
PY
