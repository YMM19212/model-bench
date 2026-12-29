"""Validate local tokenizer-only directories against ModelBench request shapes, never load weights."""

import argparse
from pathlib import Path

from modelbench.config import Config
from modelbench.family import PROFILES, infer
from modelbench.workloads import Workload, count_prompt


def check(path, trust_qwen4=False):
    profile = infer(path.name)
    if profile not in PROFILES:
        raise ValueError("无法识别 Qwen 模板 " + path.name)
    model = path.name
    cfg = Config.model_validate(
        dict(
            target=dict(
                model=model,
                base_url="http://127.0.0.1/v1",
                trust_local_tokenizer=trust_qwen4 and profile == "qwen4",
                tokenizer_path=path,
            )
        )
    )
    total = 0
    for effort in PROFILES[profile]:
        for scene in ["short_chat", "normal_chat", "rag"]:
            for cache in cfg.performance.cache_profiles + ["shared_prefix"]:
                w = Workload(cfg, scene, effort, cache, "test")
                for idx in (0, 1, 73):
                    name, body = w.build(idx)
                    n = count_prompt(w.tk, body)
                    if n != cfg.shape(name).input_tokens:
                        raise ValueError(f"{model} {effort} {scene} {cache} actual={n}")
                    total += 1
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--trust-local-qwen4", action="store_true")
    args = parser.parse_args()
    errors = 0
    for directory in args.directories:
        try:
            print(directory.name, check(directory, args.trust_local_qwen4), "PASS", flush=True)
        except Exception as exc:
            print(directory.name, type(exc).__name__, str(exc)[:240], flush=True)
            errors += 1
    raise SystemExit(1 if errors else 0)
