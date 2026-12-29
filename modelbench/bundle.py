"""Create and validate portable offline datasets. No credentials, model settings or downloads."""

import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .util import dump, read


def inventory(root):
    hashes = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("离线包不支持符号链接 " + str(path))
        if path.is_file() and path != root / "bundle.json":
            with path.open("rb") as f:
                hashes[path.relative_to(root).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    return hashes


def build(cfg, destination):
    destination = destination.resolve()
    if destination.exists():
        raise ValueError("离线包输出目录已存在")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cfg.evaluation.offline:
        raise ValueError("只支持本地题库")
    with TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "datasets"
        root.mkdir()
        for name in cfg.evaluation.datasets:
            if name == "needle_haystack":
                continue
            if name == "business":
                src = cfg.evaluation.business_file
                if not src:
                    continue
            else:
                src = cfg.evaluation.dataset_args.get(name, {}).get("dataset_id")
                if not src and name == "general_mcq":
                    continue
                if not src:
                    raise ValueError("缺少离线题库 " + name)
                src = Path(src)
            if not src.exists() or root.is_relative_to(src):
                raise ValueError("无效的本地数据源 " + name)
            if src.is_dir():
                shutil.copytree(src, root / name, symlinks=True)
            elif name == "business":
                shutil.copyfile(src, root / "business.jsonl")
            else:
                raise ValueError("标准题库必须为目录")
        meta = dict(schema=1, datasets=cfg.evaluation.datasets, hashes=inventory(root))
        dump(root / "bundle.json", meta)
        validate(root)
        root.rename(destination)


def validate(root):
    meta = read(root / "bundle.json")
    if meta.get("schema") != 1 or meta.get("hashes") != inventory(root):
        raise ValueError("离线题库清单或 SHA256 校验失败")
    names = meta["datasets"]
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(n, str) and n.replace("_", "").isalnum() for n in names)
    ):
        raise ValueError("数据集清单异常")
    for name in names:
        if name not in ("business", "needle_haystack", "general_mcq") and not any(
            f.startswith(name + "/") for f in meta["hashes"]
        ):
            raise ValueError("空题库 " + name)
    return names


def mount(section, root):
    names = validate(root)
    section.update(
        offline=True,
        datasets=names,
        business_file=str(root / "business.jsonl") if (root / "business.jsonl").is_file() else None,
    )
    options = section.setdefault("dataset_args", {})
    for name in names:
        opts = options.setdefault(name, {})
        opts.pop("local_path", None)
        opts.pop("dataset_id", None)
        if (root / name).is_dir():
            opts["dataset_id"] = str(root / name)
