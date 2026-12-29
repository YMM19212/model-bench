#!/usr/bin/env bash
set -euo pipefail
if [[ $(id -u) == 0 ]]; then bin=/usr/local/bin; else bin=$HOME/.local/bin; fi
path=${MODELBENCH_BIN:-$bin}/model-bench
if [[ -f "$path" ]] && grep -q '^# ModelBench Docker launcher' "$path"; then
    rm "$path"
    echo "已移除 ${path}，镜像、配置和测试结果保留。"
fi
