"""Translate the command line into one validated experiment, before any network I/O."""

import argparse
import math
import os
import re
import sys
from itertools import product
from pathlib import Path

import yaml

from . import __version__, presets, targets
from .config import SLO, Limit, Performance, config_from_data
from .family import PROFILES, capabilities, default_effort, infer
from .traffic import PATTERNS

PERF = ("perf", "tune", "run")


def csv(value):
    values = [part.strip() for part in value.split(",")]
    if not all(values):
        raise argparse.ArgumentTypeError("列表存在空项")
    return list(dict.fromkeys(values))


def sizes(value):
    try:
        values = [int(item) for item in csv(value)]
        if min(values) < 1:
            raise ValueError
        return list(dict.fromkeys(values))
    except ValueError:
        raise argparse.ArgumentTypeError("请传入正整数，多档用逗号分隔") from None


def seconds(value):
    match = re.fullmatch(r"(\d+(?:\.\d*)?|\.\d+)([smh]?)", value.lower())
    if not match:
        raise argparse.ArgumentTypeError("时长示例 30、180s、15m、8h")
    v = float(match[1]) * {"": 1, "s": 1, "m": 60, "h": 3600}[match[2]]
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError("时长必须大于 0")
    return v


def parser():
    top = argparse.ArgumentParser(
        prog="model-bench",
        description="大模型服务验收与容量测量。省略子命令时执行 perf。",
        epilog="示例  model-bench --input 4096 --output 512 --dry-run   |   model-bench perf -h",
    )
    variant = os.getenv("MODELBENCH_VARIANT", "python")
    top.add_argument("--version", action="version", version=f"%(prog)s {__version__} ({variant})")
    sub = top.add_subparsers(dest="command", required=True)
    targets.commands(sub, csv)
    for cmd, desc in [
        ("doctor", "环境、数据与服务诊断"),
        ("check", "连通性与计量预检"),
        ("verify", "接口与功能验证"),
        ("eval", "能力评测"),
        ("perf", "性能扫描"),
        ("tune", "自动寻优与复验"),
        ("run", "完整测试流程"),
    ]:
        p = sub.add_parser(cmd, help=desc, description=desc, allow_abbrev=False)
        p.add_argument("-c", "--config", type=Path, help="指定 YAML，替代宿主机默认配置")
        p.add_argument("--profile", choices=["quick", "full"])
        p.add_argument("--target", help="使用已保存的 Qwen 目标")
        if cmd in PERF or cmd == "doctor":
            p.add_argument("--preset", choices=list(presets.PRESETS))
        p.add_argument("--output-dir", type=Path, help="结果父目录")
        p.add_argument("--resume", type=Path, help="续测同配置的已有运行目录")
        p.add_argument("--base-url", "--url", help="服务根地址，包含 /v1")
        p.add_argument("--model")
        p.add_argument("--model-profile", choices=["openai", *PROFILES])
        p.add_argument("--metrics-url")
        p.add_argument("--hardware-url", help="可选专属设备 Prometheus 地址")
        p.add_argument("--api-key-env", help="传入环境变量名")
        p.add_argument("--tokenizer", type=Path, help="本地分词器目录")
        p.add_argument("--trust-local-tokenizer", action=argparse.BooleanOptionalAction)
        p.add_argument("--max-model-len", type=int)
        p.add_argument("--thinking", type=csv, help="思考强度，用逗号分隔")
        p.add_argument("--stream", action=argparse.BooleanOptionalAction)
        if cmd in ("run", "tune"):
            p.add_argument("--business-probes", action=argparse.BooleanOptionalAction)
        if cmd == "tune":
            p.add_argument("--dataset", type=Path)
        if cmd in ("eval", "run", "doctor"):
            p.add_argument("--bundle", type=Path, help="带 SHA256 清单的离线题库")
            p.add_argument("--dataset", type=Path, help="本地业务 JSONL")
            p.add_argument("--min-score", type=float, help="所有评测项的最低分 0~1")
            p.add_argument("--datasets", type=csv)
        if cmd == "doctor":
            p.add_argument("--local", action="store_true", help="仅校验本地模板与资源，不请求服务")
        if cmd == "verify":
            p.add_argument("--suite", dest="functional_suites", type=csv, help="功能组，用逗号分隔")
        if cmd in PERF:
            p.add_argument("--input", type=sizes, help="输入 token 数，多档用逗号分隔")
            p.add_argument("--output", type=sizes, help="最大生成 token 数，多档用逗号分隔")
            p.add_argument(
                "--fixed-output", action=argparse.BooleanOptionalAction, help="定长输出，需支持 ignore_eos"
            )
            p.add_argument("--mode", choices=["closed", "open", "both"])
            p.add_argument("--concurrency", type=sizes, help="闭环并发数，用逗号分隔")
            p.add_argument("--rate", type=csv, help="开环 RPS，用逗号分隔")
            p.add_argument("--traffic", choices=["steady", *PATTERNS], help="分段开环，--rate 指峰值")
            p.add_argument("--arrival", choices=["poisson", "fixed"])
            p.add_argument("--max-concurrency", type=int)
            p.add_argument("--max-rate", type=float)
            p.add_argument("--max-inflight", type=int)
            p.add_argument("--duration", type=seconds, help="单档时长，秒或 30s/5m/8h")
            p.add_argument("--max-point-time", type=seconds, help="单档补样时限")
            p.add_argument("--max-time", type=seconds, help="本次执行总时限，超时停止")
            p.add_argument("--requests", type=int, help="每档精确测量请求数，含最后一批完成时间")
            p.add_argument("--max-requests", type=int, help="含预热的单档保护上限")
            p.add_argument("--progress-interval", type=float, help="进度间隔秒数，0 关闭")
            p.add_argument("--success-rate", type=float)
            p.add_argument("--joint-rate", type=float)
            p.add_argument("--seed", type=int)
            p.add_argument("--cache-mode", type=csv)
            p.add_argument("--prefix-ratio", type=float)
            p.add_argument("--corpus", type=Path)
            p.add_argument("--trace", type=Path)
            p.add_argument("--trace-speed", type=float)
            p.add_argument("--min-requests", type=int)
            p.add_argument("--repetitions", "--repeat", type=int, help="扫描轮数或寻优候选复测总轮数")
            p.add_argument("--warmup", help="auto、off 或预热请求数")
            p.add_argument("--ttft", type=float, help="P95 首字上限，毫秒")
            p.add_argument("--tpot", type=float, help="P95 每 token 上限，毫秒")
            p.add_argument("--e2e", type=float, help="P95 端到端上限，毫秒")
            p.add_argument(
                "--exclusive", action=argparse.BooleanOptionalAction, help="确认已取得独占测试窗口"
            )
            p.add_argument("--suite", choices=["long-context", "replay"])
            p.add_argument("--scene", action="append", help="选择已配置的场景，可重复")
            p.add_argument("--dry-run", action="store_true", help="只打印测试矩阵，不发请求")
    c = sub.add_parser("compare", help="比较两次运行")
    c.add_argument("left", type=Path, nargs="?")
    c.add_argument("right", type=Path, nargs="?")
    c.add_argument("--targets", type=csv, help="比较两个目标最近同方案的 run、perf 或 eval 结果")
    c.add_argument("--output", type=Path)
    r = sub.add_parser("report", help="从已保存的明细重新生成报告")
    r.add_argument("directory", type=Path, nargs="?")
    r.add_argument("--latest", action="store_true")
    return top


def parse_args(argv):
    args = list(argv)
    if not args:
        args = ["--help"]
    if args[0] == "soak":
        if any(a.split("=")[0] == "--preset" for a in args):
            parser().error("soak 已指定方案")
        args = ["perf", "--preset", "soak", *args[1:]]
    if args[0].startswith("-") and args[0] not in ("--version", "--help", "-h"):
        args.insert(0, "perf")
    # Keep the original modelbench --output DIRECTORY form for explicit commands.
    if args[0] not in ("compare", "report"):
        for i, token in enumerate(args):
            opt, sep, val = token.partition("=")
            if opt != "--output":
                continue
            if not sep and i + 1 < len(args):
                val = args[i + 1]
            if args[0] not in PERF or (
                val
                and not val.startswith("-")
                and (
                    Path(sys.argv[0]).name == "modelbench" and not all(s.isdigit() for s in val.split(","))
                )
            ):
                args[i] = "--output-dir" + (sep + val if sep else "")
    return parser().parse_args(args)


def set_options(section, **kwargs):
    section.update({key: v for key, v in kwargs.items() if v is not None})


def performance(data, args):
    p = data.setdefault("performance", {})
    closed = p.setdefault("closed", {})
    op = p.setdefault("open", {})
    scan = not args.optimize
    if args.traffic:
        op["traffic"] = args.traffic
    if op.get("traffic", "steady") != "steady":
        if (
            args.command != "perf"
            or args.mode not in (None, "open")
            or args.requests
            or args.suite
            or args.trace
            or args.arrival == "poisson"
            or args.warmup == "auto"
            or args.preset
        ):
            raise ValueError("分段流量仅用于开环 perf，需固定间隔和非自适应预热")
        if not (args.rate or op.get("rates")):
            raise ValueError("分段流量需要 --rate 指定峰值")
        args.mode = "open"
        args.arrival = "fixed"
        p.setdefault("warmup", {})["adaptive"] = False
    if args.trace and args.preset:
        raise ValueError("回放不能与预设混用")
    if args.trace:
        if args.suite and args.suite != "replay":
            raise ValueError("--trace 只允许回放")
        args.suite = "replay"
        p["trace"] = args.trace.resolve()
    if args.trace_speed is not None and args.suite != "replay":
        raise ValueError("--trace-speed 需要回放")
    if args.requests is not None and (
        args.duration or args.min_requests is not None or not scan or args.suite
    ):
        raise ValueError("--requests 仅用于按数量扫描，不能与时长、最少请求数、专项或寻优混用")
    if args.prefix_ratio is not None and not args.cache_mode:
        args.cache_mode = ["shared_prefix"]
    if args.prefix_ratio is not None and "shared_prefix" not in args.cache_mode:
        raise ValueError("--prefix-ratio 需要 shared_prefix")
    set_options(
        p,
        exact_requests=args.requests,
        max_point_seconds=args.max_point_time,
        max_requests=args.max_requests,
        progress_interval=args.progress_interval,
        prefix_ratio=args.prefix_ratio,
        corpus=args.corpus.resolve() if args.corpus else None,
        trace_speed=args.trace_speed,
    )
    set_options(
        data.setdefault("generation", {}), seed=args.seed, send_seed=True if args.seed is not None else None
    )
    set_options(data.setdefault("slo", {}), success_rate=args.success_rate, joint_rate=args.joint_rate)
    if args.max_rate is not None:
        op["max_rate"] = args.max_rate
    if args.preset and not args.rate and args.max_rate is not None:
        op["rates"] = [min(float(r), args.max_rate) for r in op.get("rates", [])]
    if args.preset and not args.concurrency and args.max_concurrency is not None:
        closed["levels"] = [v for v in closed.get("levels", []) if v <= args.max_concurrency]
    if args.scene and args.preset and not args.suite:
        p["workloads"] = list(dict.fromkeys(args.scene))
    if args.suite == "replay" and (
        args.mode not in (None, "open")
        or any(
            v is not None
            for v in (
                args.min_requests,
                args.fixed_output,
                args.thinking,
                args.cache_mode,
                args.corpus,
                args.ttft,
                args.tpot,
                args.e2e,
                args.seed,
                args.max_rate,
                args.max_concurrency,
            )
        )
    ):
        raise ValueError("回放的参数与时序由 trace 决定")
    shape = args.input or args.output
    if shape and (args.scene or args.suite):
        raise ValueError("自定义长度与 --scene 或 --suite 不能同时使用")
    if args.suite == "replay" and any(
        (
            args.rate,
            args.concurrency,
            args.arrival,
            args.warmup,
            args.duration,
            args.repetitions,
            args.fixed_output,
        )
    ):
        raise ValueError("回放的时序和请求由 trace 决定")
    if args.mode == "closed" and (args.rate or args.arrival) or args.mode == "open" and args.concurrency:
        raise ValueError("闭环使用 --concurrency，开环使用 --rate 和 --arrival")
    if args.mode is None:
        if args.arrival and args.concurrency and not args.rate:
            raise ValueError("并发与到达方式混用时需指定 --mode both 或 --rate")
        if args.rate and args.concurrency:
            args.mode = "both"
        elif args.rate or args.arrival:
            args.mode = "open"
        elif args.concurrency or (scan and (shape or not args.config and not args.preset)):
            args.mode = "closed"
    if shape:
        names = []
        shapes = p.setdefault("shapes", {})
        for i, o in product(args.input or [4096], args.output or [512]):
            name = f"tokens_{i}_{o}"
            shapes[name] = dict(input_tokens=i, output_tokens=o)
            names.append(name)
        p["workloads"] = names
        if scan:
            p["cache_profiles"] = ["low_reuse"]
            if not args.thinking:
                gen = data.setdefault("generation", {})
                gen["reasoning_effort"] = gen.get("reasoning_effort", ["default"])[:1]
    if (
        scan
        and not args.suite
        and (
            shape
            or not args.preset
            and (not args.config or os.getenv("MODELBENCH_CONFIG") == str(args.config))
        )
    ):
        if not args.concurrency and (
            shape or (not closed.get("levels") and not data["target"].get("exclusive"))
        ):
            closed["levels"] = [1]
        if (
            not args.rate
            and args.mode in ("open", "both", None)
            and (shape or (not op.get("rates") and not data["target"].get("exclusive")))
        ):
            op["rates"] = [min(1.0, float(op.get("max_rate", 100)))]
    set_options(p, cache_profiles=args.cache_mode)
    set_options(closed, levels=args.concurrency, max_concurrency=args.max_concurrency)
    set_options(
        op, rates=args.rate, arrival=args.arrival, max_rate=args.max_rate, max_inflight=args.max_inflight
    )
    set_options(data["target"], exclusive=args.exclusive)
    set_options(
        data.setdefault(args.profile, {}),
        duration=args.duration,
        min_requests=args.requests if args.requests is not None else args.min_requests,
    )
    if args.repetitions is not None:
        if scan:
            p["scan_repetitions"] = args.repetitions
        else:
            if args.profile == "full" and args.repetitions < 3:
                raise ValueError("正式寻优至少需要 3 轮")
            data.setdefault("optimization", {})["repetitions"] = args.repetitions
            if args.profile == "quick":
                data["optimization"]["quick_repetitions"] = args.repetitions
    if args.fixed_output is not None:
        p["data_mode"] = "fixed" if args.fixed_output else "natural"
    if args.warmup is not None:
        w = p.setdefault("warmup", {})
        w.update(enabled=args.warmup != "off", adaptive=args.warmup == "auto")
        if args.warmup not in ("off", "auto"):
            w["min_requests"] = int(args.warmup)
    if any(v is not None for v in (args.ttft, args.tpot, args.e2e)):
        slo = SLO.model_validate(data.get("slo", {}))
        names = set(p.get("workloads", ["short_chat", "rag", "mixed"]))
        if "mixed" in names:
            names.remove("mixed")
            names.update(p.get("mix", Performance().mix))
        if args.suite == "long-context":
            names = {"128k", "256k", "near_limit"}
        for name in names:
            limit = slo.limit(name)
            updates = limit.model_dump()
            set_options(updates, p95_ttft_ms=args.ttft, p95_tpot_ms=args.tpot, p95_e2e_ms=args.e2e)
            slo.limits[name] = Limit.model_validate(updates)
        data["slo"] = slo.model_dump()


def resolve(args):
    default = os.getenv("MODELBENCH_CONFIG")
    named = args.target or (not args.config and not args.model and targets.current())
    args.selected_target = named or None
    if not args.config and default and not named:
        args.config = Path(default)
    if named and not args.config:
        data = targets.load(named)
    elif args.config:
        data = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("YAML 应为配置对象")
    else:
        data = {
            "target": {"base_url": "http://127.0.0.1:8000/v1"},
            "performance": {"workloads": ["normal_chat"]},
        }
        if not args.model:
            if not getattr(args, "dry_run", False):
                raise ValueError("请配置目标模型，使用 --model 或 -c 指定 YAML")
            data["target"]["model"] = "dry-run"
    if named and args.config:
        managed = targets.load(named)
        data["target"] = managed["target"]
        data.setdefault("generation", {})["reasoning_effort"] = managed["generation"]["reasoning_effort"]
    target = data.setdefault("target", {})
    if (
        args.model
        and args.model != target.get("model")
        or args.model_profile
        and args.model_profile != target.get("model_profile")
    ):
        model = args.model or target["model"]
        profile = args.model_profile or infer(model) or "openai"
        data["target"] = target = dict(
            base_url=target["base_url"],
            model=model,
            model_profile=profile,
            capabilities=capabilities(profile, model),
        )
        data["name"] = "modelbench"
        data["generation"] = {"reasoning_effort": [default_effort(profile)]}
        data.setdefault("performance", {})["data_mode"] = "natural"
    if args.base_url and args.base_url.rstrip("/") != target.get("base_url"):
        for key in (
            "metrics_url",
            "hardware_url",
            "api_key_env",
            "deployment",
            "device_count",
            "exclusive",
        ):
            target.pop(key, None)
    if args.tokenizer:
        target["trust_local_tokenizer"] = False
    elif not target.get("tokenizer_path") and infer(target.get("model", "")):
        auto = targets.home() / "tokenizers" / target["model"].split("/")[-1]
        if auto.is_dir():
            target.update(tokenizer_path=str(auto.resolve()), trust_local_tokenizer=False)
    set_options(
        target,
        trust_local_tokenizer=args.trust_local_tokenizer,
        model=args.model,
        base_url=args.base_url,
        metrics_url=args.metrics_url,
        hardware_url=args.hardware_url,
        model_profile=args.model_profile,
        api_key_env=args.api_key_env,
        max_model_len=args.max_model_len,
        tokenizer_path=args.tokenizer.resolve() if args.tokenizer else None,
    )
    args.preset = getattr(args, "preset", None)
    presets.apply(data, args)
    args.optimize = (
        args.command == "tune" or args.command == "run" and args.preset not in ("smoke", "quick")
    )
    set_options(data.setdefault("generation", {}), reasoning_effort=args.thinking, stream=args.stream)
    if args.command in PERF:
        performance(data, args)
    if args.command == "verify" and args.functional_suites:
        data.setdefault("functional", {})["suites"] = args.functional_suites
    if args.command in ("run", "tune"):
        set_options(data.setdefault("optimization", {}), business_probes=args.business_probes)
        if args.command == "tune" and args.dataset:
            data.setdefault("evaluation", {})["business_file"] = args.dataset.resolve()
            data["optimization"]["business_probes"] = True
        if args.command == "tune" and args.dataset and args.business_probes is False:
            raise ValueError("tune 的 --dataset 用于业务配对，与 --no-business-probes 冲突")
        if args.business_probes and not args.optimize:
            raise ValueError("业务配对复验只用于自动寻优")
    if args.command in ("run", "eval", "doctor"):
        e = data.setdefault("evaluation", {})
        if args.bundle:
            from .bundle import mount

            if args.dataset:
                raise ValueError("--dataset 与 --bundle 不能混用")
            mount(e, args.bundle.resolve())
            if args.datasets and set(args.datasets) - set(e["datasets"]):
                raise ValueError("所选数据集不在离线包中")
        if args.dataset:
            if args.datasets and "business" not in args.datasets:
                raise ValueError("--dataset 必须包含 business")
            e["business_file"] = args.dataset.resolve()
            e["datasets"] = args.datasets or ["business"]
        elif args.datasets:
            e["datasets"] = args.datasets
        if args.min_score is not None:
            e["thresholds"] = {name: args.min_score for name in e.get("datasets", ["business"])}
    cfg = config_from_data(data, args.config.resolve().parent if args.config else Path.cwd())
    if (
        args.command in PERF
        and not cfg.generation.stream
        and (args.ttft is not None or args.tpot is not None)
    ):
        raise ValueError("TTFT 和 TPOT 阈值要求开启流式输出")
    if args.command in PERF:
        p = cfg.performance
        if args.suite == "replay" and (
            getattr(args, "dataset", None)
            or getattr(args, "datasets", None)
            or getattr(args, "min_score", None) is not None
            or getattr(args, "bundle", None)
        ):
            raise ValueError("回放不执行题库评测")
        if args.suite == "long-context" and (
            getattr(args, "dataset", None)
            or getattr(args, "datasets", None)
            or getattr(args, "bundle", None)
        ):
            raise ValueError("超长专项仅执行长文检索")
        if args.preset == "soak" and (args.repetitions or 1) != 1:
            raise ValueError("soak 只允许一轮")
        if p.exact_requests:
            getattr(cfg, args.profile).min_requests = p.exact_requests
        if p.exact_requests and (
            args.optimize
            or args.suite
            or args.duration
            or args.min_requests is not None
            or p.exact_requests > p.max_requests
        ):
            raise ValueError("精确请求数与方案或保护上限冲突")
        if (
            args.mode == "closed"
            and (args.max_rate is not None or args.max_inflight is not None)
            and args.command == "perf"
        ):
            raise ValueError("闭环 perf 不使用 --max-rate、--max-inflight")
        if args.mode == "open" and p.open.rates and args.max_concurrency is not None:
            raise ValueError("开环已指定速率，不使用 --max-concurrency")
        if args.mode == "both":
            p.modes = ["closed", "open"]
        if args.preset == "soak" and any(
            len(items) > 1
            for items in [
                p.workloads,
                p.closed.levels,
                p.open.rates,
                cfg.generation.reasoning_effort,
                p.cache_profiles,
            ]
        ):
            raise ValueError("soak 只允许一个场景和一个负载")
    if args.command in PERF and (args.input or args.output):
        for name in cfg.performance.workloads:
            s = cfg.shape(name)
            if s.input_tokens + s.output_tokens > cfg.target.max_model_len:
                raise ValueError("输入加输出超过 max_model_len")
        if not args.dry_run and not cfg.target.tokenizer_path:
            raise ValueError("指定 token 长度需要匹配的分词器，请设置 --tokenizer 或 target.tokenizer_path")
    if (
        args.command in ("eval", "run")
        and not getattr(args, "suite", None)
        and not getattr(args, "dry_run", False)
        and os.getenv("MODELBENCH_VARIANT") == "lite"
        and set(cfg.evaluation.datasets) - {"business", "needle_haystack"}
    ):
        raise ValueError("Lite 支持 business、needle_haystack，标准数据集请切换 Full 镜像")
    args.output_dir = args.output_dir or Path(os.getenv("MODELBENCH_OUTPUT_DIR", "results"))
    return cfg
