"""Named Qwen targets. Persist only validated connection metadata, never API key values."""

import os
import re
from pathlib import Path

import yaml

from .config import Config, Functional
from .family import PROFILES, capabilities, default_effort, infer
from .util import dump, read

DATASETS = "business needle_haystack general_mcq ceval cmmlu cmath math_500 ifeval multi_if general_fc longbench_v2 ocr_bench mmmu_pro".split()


def home():
    return Path(os.getenv("MODELBENCH_HOME", "~/.local/share/model-bench")).expanduser()


def find_tokenizer(model):
    """Only consider local Qwen model IDs, never infer a vocabulary from family alone."""
    parts = model.split("/")
    if not infer(model) or any(v in ("", ".", "..") for v in parts):
        return None
    name = parts[-1]
    roots = [home() / "tokenizers"]
    if extra := os.getenv("MODELBENCH_TOKENIZER_ROOT"):
        roots.append(Path(extra).expanduser())

    def normalize(value):
        return value.casefold().replace("_", "-")

    for root in roots:
        if not root.is_dir():
            continue
        # An explicit organization beats a flat alias. Also support flat
        # directories containing the weights and tokenizer side by side.
        if len(parts) == 2 and (root / model).is_dir():
            return (root / model).resolve()
        if (root / name).is_dir():
            return (root / name).resolve()
        matches = set()
        for folder in root.iterdir():
            if not folder.is_dir():
                continue
            candidate = normalize(folder.name)
            if candidate == normalize(name):
                matches.add(folder.resolve())
            elif candidate.startswith("models--") and candidate.endswith("--" + normalize(name)):
                if len(parts) == 2 and candidate != "models--" + normalize(model.replace("/", "--")):
                    continue
                for snapshot in (folder / "snapshots").glob("*"):
                    if (snapshot / "tokenizer_config.json").is_file():
                        matches.add(snapshot.resolve())
        if len(matches) == 1:
            return matches.pop()
        if matches:
            raise ValueError(f"{name} 匹配多个分词器，请用 --tokenizer 指定目录")
    return None


def path(name):
    if not re.fullmatch(r"[\w-][\w.-]{0,63}", name):
        raise ValueError("目标名只允许字母、数字、中文、连字符、点及下划线")
    return home() / "targets" / (name + ".json")


def current():
    f = home() / "targets" / ".active"
    return read(f) if f.exists() else None


def load(name):
    f = path(name)
    if not f.is_file():
        raise ValueError("未找到目标 " + name)
    data = read(f)
    cfg = Config.model_validate(data)
    if cfg.target.model_profile not in PROFILES:
        raise ValueError("目标管理仅支持 Qwen 家族")
    return data


def manage(args):
    action = args.action
    if action == "list":
        active = current()
        for f in sorted((home() / "targets").glob("*.json")):
            t = load(f.stem)["target"]
            print("*" if f.stem == active else " ", f.stem, t["model"], t["model_profile"], t["base_url"])
        return
    if action == "reset":
        (home() / "targets" / ".active").unlink(missing_ok=True)
        print("已恢复默认配置")
        return
    f = path(args.name)
    if action == "add":
        if f.exists() and not args.replace:
            raise ValueError("目标已存在，确认更新请加 --replace")
        profile = args.model_profile or infer(args.model)
        if profile not in PROFILES:
            raise ValueError("仅适配 Qwen 对话模型。服务别名请显式指定 --model-profile")
        tk = args.tokenizer.resolve() if args.tokenizer else None
        if tk and not tk.is_dir():
            raise ValueError("本地分词器目录不存在")
        if tk and os.getenv("MODELBENCH_CONTAINER") and not tk.is_relative_to(home() / "tokenizers"):
            raise ValueError("保存目标请将分词器放入 " + str(home() / "tokenizers"))
        if args.trust_local_tokenizer and not tk:
            raise ValueError("需同时指定受信任的分词器目录")
        t = dict(
            model=args.model,
            base_url=args.base_url,
            model_profile=profile,
            api_key_env=args.api_key_env,
            metrics_url=args.metrics_url,
            max_model_len=args.max_model_len,
            tokenizer_path=str(tk) if tk else None,
            trust_local_tokenizer=args.trust_local_tokenizer,
            capabilities=args.capabilities or capabilities(profile, args.model),
        )
        data = dict(
            name=args.name,
            target=t,
            generation=dict(reasoning_effort=[default_effort(profile)]),
            performance=dict(workloads=["normal_chat"], modes=["closed"]),
        )
        Config.model_validate(data)
        dump(f, data)
        print("已保存", args.name, "· 使用 model-bench target use", args.name)
    elif action == "use":
        load(args.name)
        dump(f.parent / ".active", args.name)
        print("当前目标", args.name)
    else:
        print(yaml.safe_dump(load(args.name), allow_unicode=True, sort_keys=False))


def commands(sub, csv):
    p = sub.add_parser("target", help="管理 Qwen 测试目标")
    actions = p.add_subparsers(dest="action", required=True)
    for name in ["list", "reset", "inspect", "use", "add"]:
        a = actions.add_parser(name)
        if name not in ("list", "reset"):
            a.add_argument("name")
    a.add_argument("--url", "--base-url", dest="base_url", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--model-profile", choices=list(PROFILES))
    a.add_argument("--tokenizer", type=Path)
    a.add_argument("--max-model-len", type=int, default=32768)
    a.add_argument("--api-key-env")
    a.add_argument("--metrics-url")
    a.add_argument("--capabilities", type=csv, help="完整能力清单，逗号分隔")
    a.add_argument("--trust-local-tokenizer", action="store_true")
    a.add_argument("--replace", action="store_true")
    sub.add_parser("list", help="列出可选项").add_argument(
        "kind", choices=["presets", "datasets", "suites", "profiles"]
    )
    sub.add_parser("history", help="列出最近的结果").add_argument("--limit", type=int, default=10)


def listing(kind, presets):
    items = {"presets": presets, "profiles": PROFILES, "datasets": DATASETS, "suites": Functional().suites}[
        kind
    ]
    for name in items:
        print(name, items[name] if isinstance(items, dict) else "")
