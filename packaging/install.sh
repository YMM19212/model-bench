#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
read -r variant arch version < release.txt
case "$arch" in amd64|arm64) ;; *) echo "不支持的架构" >&2; exit 2 ;; esac
case "$variant" in lite|full) ;; *) echo "不支持的镜像" >&2; exit 2 ;; esac
if [[ $(id -u) == 0 ]]; then
    home=${MODELBENCH_HOME:-/data/model-bench}
    bin=${MODELBENCH_BIN:-/usr/local/bin}
else
    home=${MODELBENCH_HOME:-$HOME/.local/share/model-bench}
    bin=${MODELBENCH_BIN:-$HOME/.local/bin}
fi
if [[ -e "$bin/model-bench" ]] && ! grep -q '^# ModelBench Docker launcher' "$bin/model-bench"; then
    echo "$bin/model-bench 已存在，请用 MODELBENCH_BIN 指定其他目录" >&2
    exit 2
fi
mkdir -p "$home"/{targets,configs,tokenizers,datasets,fonts,results} "$bin"
home=$(cd "$home" && pwd -P)
docker load -i image.tar.gz
image=model-bench:$version-$variant-$arch
docker run --network none --rm --pull=never --platform "linux/$arch" "$image" --version
if [[ ! -e "$home/configs/default.yaml" ]]; then cp default.yaml "$home/configs/"; fi
if [[ -d qwen4 && ! -e "$home/tokenizers/qwen4" ]]; then cp -R qwen4 "$home/tokenizers/"; fi
tmp=$(mktemp "$bin/.model-bench.XXXXXX")
trap 'rm -f "$tmp"' EXIT
{
    head -n 2 model-bench
    printf 'installed_home=%q\ninstalled_image=%q\ninstalled_platform=%q\n' "$home" "$image" "linux/$arch"
    tail -n +3 model-bench
} >"$tmp"
chmod 755 "$tmp"
mv -f "$tmp" "$bin/model-bench"
printf '已安装 %s\n默认配置 %s\n结果目录 %s\n' "$bin/model-bench" "$home/configs/default.yaml" "$home/results"
"$bin/model-bench" --input 4096 --output 512 --dry-run
