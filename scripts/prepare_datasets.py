"""Print the ModelScope sources pinned by EvalScope. Download only explicitly requested sets."""

import argparse
import json
from importlib.util import find_spec
from pathlib import Path

from modelbench.config import load_config


def main():
    parser = argparse.ArgumentParser(description="查看 EvalScope 题库来源，按名称准备离线快照")
    parser.add_argument("-c", "--config", default="configs/qwen4.yaml")
    parser.add_argument(
        "--download", nargs="+", metavar="NAME", help="下载选中的数据集。未指定时只列出来源"
    )
    parser.add_argument("--revision", help="指定单一数据集的版本")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = Path(find_spec("evalscope").origin).parent / "benchmarks" / "_meta"
    entries = {}
    for name in cfg.evaluation.datasets:
        if name in ("business", "general_mcq", "needle_haystack"):
            continue
        meta = root / (name + ".json")
        if not meta.exists():
            parser.error("本地 EvalScope 缺少元数据 " + name)
        source = json.loads(meta.read_text(encoding="utf-8"))["meta"]["dataset_id"]
        path = cfg.evaluation.dataset_args.get(name, {}).get("dataset_id")
        print(name, source, "→", path or "未设置目录")
        entries[name] = (source, path)
    if not args.download:
        return
    if not cfg.evaluation.offline or args.revision and len(args.download) != 1:
        parser.error("请使用离线配置。指定 revision 时仅能下载一个数据集")
    for key in args.download:
        if key not in entries or not entries[key][1]:
            parser.error("请配置评测集及本地目录 " + key)
    from modelscope import dataset_snapshot_download

    for key in args.download:
        source, path = entries[key]
        target = Path(path)
        # Keep a partial download separate. Offline checks must see only complete directories.
        staging = target.with_name(target.name + ".partial")
        if target.exists():
            print("已存在，跳过", target)
            continue
        target.parent.mkdir(exist_ok=True, parents=True)
        dataset_snapshot_download(dataset_id=source, revision=args.revision, local_dir=str(staging))
        staging.rename(target)
        print("已保存", target)


if __name__ == "__main__":
    main()
