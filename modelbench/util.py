import hashlib
import json
import os
import tempfile
from pathlib import Path

import yaml


def dump(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        if path.suffix == ".yaml":
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
        else:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(f.name, path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path} 第 {i} 行不是有效 JSON") from exc


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


def snapshot(cfg):
    raw = cfg.model_dump(mode="json")
    raw["target"]["capabilities"] = sorted(cfg.target.capabilities)
    # Preserve signatures of 0.1 runs when using the original repeat policy.
    if raw["performance"]["scan_repetitions"] == 1:
        raw["performance"].pop("scan_repetitions")
    if raw["optimization"]["quick_repetitions"] is None:
        raw["optimization"].pop("quick_repetitions")
    return raw
