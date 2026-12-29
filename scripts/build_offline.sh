#!/usr/bin/env bash
# 在与离线目标相同的操作系统、CPU 架构和 Python 版本上执行。
set -euo pipefail
cd "$(dirname "$0")/.."
dest="$PWD/dist/offline"
mkdir -p "$dest/wheels"
uv export --frozen --no-dev --no-emit-project --no-hashes --output-file "$dest/requirements.txt" >/dev/null
uv build --wheel --out-dir "$dest/wheels"
uv run --frozen --with pip python -m pip wheel --no-deps -r "$dest/requirements.txt" --wheel-dir "$dest/wheels"
cp -R configs "$dest/"
cp README.md "$dest/"
cd "$dest"
uv run --no-project --python 3.12 python - <<'PY'
from pathlib import Path
import hashlib
with open('SHA256SUMS','w',encoding='utf-8') as out:
    for path in sorted(Path('wheels').glob('*.whl')):
        with path.open('rb') as f:
            print(hashlib.file_digest(f,'sha256').hexdigest(),' ',path,sep='',file=out)
PY
printf '离线依赖和程序已写入 %s\n' "$dest"
