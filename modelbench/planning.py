"""Shared dry-run and execution planning. All checks here are local and read-only."""

import os
import platform
import shutil
from importlib.metadata import version
from pathlib import Path

import psutil

from . import __version__
from .util import fingerprint, jsonl
from .workloads import cjk_font

ASSETS = Path(__file__).parent / "assets"


def runtime():
    details = dict(
        modelbench=__version__,
        evalscope=version("evalscope"),
        python=platform.python_version(),
        os=platform.system(),
        arch=platform.machine(),
        cpu_count=os.cpu_count(),
        memory_bytes=psutil.virtual_memory().total,
        variant=os.getenv("MODELBENCH_VARIANT", "python"),
        image=os.getenv("MODELBENCH_IMAGE"),
        method="scheduled-v2",
    )
    details["identity"] = fingerprint(details)
    return details


def resources(cfg, datasets, formal=False):
    errors, warnings = [], []
    t = cfg.target
    if t.tokenizer_path and not t.tokenizer_path.is_dir():
        errors.append("找不到分词器 " + str(t.tokenizer_path))
    if not t.tokenizer_path:
        (errors if formal else warnings).append("缺少本地分词器，无法校准输入 token")
    if t.api_key_env and not os.getenv(t.api_key_env):
        errors.append("未设置环境变量 " + t.api_key_env)
    if not t.metrics_url:
        warnings.append("未配置服务端监控，不能确认服务排队和空闲状态")
    if "vision" in t.capabilities and "vision" in cfg.functional.suites and not cjk_font():
        warnings.append("缺少中文字体，OCR 用例将跳过")
    for name in datasets:
        if name == "business":
            path = cfg.evaluation.business_file or ASSETS / "business.jsonl"
            if not path.is_file():
                errors.append("缺少业务题 " + str(path))
            else:
                n = 0
                for n, case in enumerate(jsonl(path), 1):
                    if (
                        not isinstance(case, dict)
                        or not all(
                            isinstance(case.get(k), str) and case[k].strip() for k in ("category", "prompt")
                        )
                        or "expected" not in case
                    ):
                        errors.append(f"业务题第 {n} 条缺少 category、prompt 或 expected")
                        break
                if not n:
                    errors.append("业务题文件为空")
                if not cfg.evaluation.business_file:
                    warnings.append("内置业务示例仅供流程验证")
        elif name == "needle_haystack":
            if not t.tokenizer_path:
                errors.append("长文检索需要分词器")
        else:
            if os.getenv("MODELBENCH_VARIANT") == "lite":
                errors.append(name + " 需要 Full 镜像")
            path = cfg.evaluation.dataset_args.get(name, {}).get("dataset_id")
            if name == "general_mcq" and not path:
                path = ASSETS / "mcq"
                warnings.append("内置选择题仅供流程验证")
            if cfg.evaluation.offline and (
                not path or not Path(path).exists() or Path(path).is_dir() and not any(Path(path).iterdir())
            ):
                errors.append("缺少离线数据 " + name)
            if name in ("ocr_bench", "mmmu_pro") and "vision" not in t.capabilities:
                errors.append(name + " 需要视觉能力")
    return dict(errors=errors, warnings=warnings)


def plan(cfg, args, names, modes):
    from .presets import CHAT_SCENES
    from .tune import closed_levels, open_levels

    p = cfg.performance
    b = getattr(cfg, args.profile)
    calibration = "open" in modes and not p.open.rates
    closed = closed_levels(cfg) if "closed" in modes or calibration else []
    rates = open_levels(cfg, None) if "open" in modes else []
    runs = cfg.optimization.rounds(args.profile) if args.optimize else p.scan_repetitions
    shapes = {s: cfg.shape(s).model_dump() for s in names if s != "mixed"}
    if "mixed" in names:
        shapes["mixed"] = dict(weights=p.mix, shapes={s: cfg.shape(s).model_dump() for s in p.mix})
    items = set(names) - {"mixed"}
    if "mixed" in names:
        items.update(p.mix)
    datasets = (
        (["needle_haystack"] if args.suite == "long-context" else cfg.evaluation.datasets)
        if args.command == "run"
        else []
    )
    checks = resources(cfg, datasets, args.profile == "full" and args.optimize)
    if args.preset in ("quick", "full") and not (args.scene or args.input or args.output):
        omitted = [s for s in CHAT_SCENES if s not in names]
        if omitted:
            checks["warnings"].append("上下文不足，已跳过性能场景 " + "、".join(omitted))
    if (
        args.command == "run"
        and args.preset == "full"
        and not (args.datasets or args.dataset or args.bundle)
    ):
        if "needle_haystack" not in datasets:
            checks["warnings"].append("长文检索未启用，需要本地分词器和至少 1536 token 上下文")
        if "general_mcq" not in datasets:
            checks["warnings"].append("Lite 不包含 EvalScope 选择题，已跳过 general_mcq")
    if not cfg.target.exclusive and (
        args.optimize or calibration or "closed" in modes and not p.closed.levels
    ):
        checks["errors"].append("实际执行前需要独占窗口，确认后加 --exclusive")
    pressure_requests = 0
    if args.optimize and args.profile == "full":
        from .confidence import upper95

        n = max(100, cfg.optimization.quality_per_class)
        if cfg.optimization.quality_check and not cfg.optimization.business_probes:
            classes = 1 if names == ["vision"] else 2 + int("tool_call" in cfg.target.capabilities)
            pressure_requests = (n * classes - 1) * max(4, p.turns if "multi_turn" in names else 1) + (
                p.turns if "multi_turn" in names else 1
            )
        if cfg.optimization.quality_check and upper95(0, n) * 100 > cfg.optimization.max_quality_drop_pp:
            checks["warnings"].append(
                "当前配对样本即使全对也无法满足质量下降上界，请增加 quality_per_class"
            )
        if (
            min(b.duration / 180, b.min_requests / 200, b.sustain / 1800) < 1
            or not cfg.optimization.quality_check
            or not (p.warmup.enabled and p.warmup.adaptive and p.warmup.exclude_overlap)
        ):
            checks["warnings"].append("预算、预热或质量检查不足，无法给出正式推荐")
    if args.optimize and cfg.optimization.business_probes:
        from .quality import probes

        n = cfg.optimization.quality_per_class
        try:
            cases = probes(
                cfg,
                max(100, n) if args.profile == "full" else min(n, 5),
                cfg.generation.reasoning_effort[0],
                names[0],
            )
            pressure_requests = (len(cases) - 1) * max(4, p.turns if "multi_turn" in names else 1) + (
                p.turns if "multi_turn" in names else 1
            )
        except (KeyError, TypeError, ValueError, OSError) as exc:
            checks["errors"].append("配对业务题不可用 " + str(exc))
    if pressure_requests > p.max_requests:
        checks["errors"].append("单档请求保护上限无法覆盖质量配对")
    if pressure_requests:
        minimum = pressure_requests / max(b.duration, p.max_point_seconds)
        checks["warnings"].append(
            f"质量复验单档约需 {pressure_requests} 次测量请求，低于 {minimum:.2f} RPS 时可能超时，可调整 --max-point-time 或题量"
        )
    if p.open.traffic != "steady":
        from .traffic import PATTERNS

        ratios = PATTERNS[p.open.traffic]
        if any(rate * b.duration * sum(ratios) / len(ratios) < b.min_requests - 1 for rate in rates):
            checks["errors"].append("分段计划无法达到最少请求数，请调整时长或 --min-requests")
    if p.corpus and not p.corpus.is_file():
        checks["errors"].append("未找到输入语料")
    for name in sorted(items):
        shape = cfg.shape(name)
        length = shape.input_tokens + shape.output_tokens
        if name == "multi_turn":
            length += (p.turns - 1) * (shape.output_tokens + 80)
        if length > cfg.target.max_model_len:
            checks["errors"].append(name + " 超过服务上下文")
        if name == "vision" and "vision" not in cfg.target.capabilities:
            checks["errors"].append("未声明视觉能力")
        if (
            name in ("128k", "256k", "near_limit") or p.data_mode == "fixed" or args.input or args.output
        ) and not cfg.target.tokenizer_path:
            checks["errors"].append(name + " 需要本地分词器")
    variants = len(p.cache_profiles) * len(cfg.generation.reasoning_effort)
    nc = len(names) * variants if closed else 0
    no = len([n for n in names if n != "multi_turn"]) * variants if "open" in modes else 0
    first = nc * len(closed) + no * (len(rates) or 8)
    groups = nc + no
    # Planning scenario assumes one winning point per study, two neighbors, one verification.
    tuned = groups - (nc if "closed" not in modes else 0)
    extra = (
        tuned * ((runs - 1) * 3 + int(cfg.optimization.quality_check))
        if args.optimize
        else first * (runs - 1)
    )
    points = first + extra + (tuned if args.optimize else 0)
    scan_seconds = (first + extra) * b.duration
    sustain_seconds = tuned * b.sustain if args.optimize else 0
    measure = scan_seconds + sustain_seconds
    span = max(b.duration, b.sustain if args.optimize else 0)
    if no and (max(rates) if rates else p.open.max_rate) * span >= p.max_requests:
        checks["warnings"].append("较高开环负载可能耗尽单档请求上限")
    stability_seconds = 3 * p.warmup.window * points if p.warmup.enabled and p.warmup.adaptive else 0
    measure += stability_seconds
    if b.min_requests >= p.max_requests and p.warmup.enabled or b.min_requests > p.max_requests:
        checks["errors"].append("测量请求预算超过保护上限")
    if args.max_time and measure >= args.max_time and not p.exact_requests:
        checks["warnings"].append("测量预算已达到或超过 --max-time，可能只得到部分结果")
    if args.preset == "soak" and (runs != 1 or len(modes) != 1):
        checks["errors"].append("soak 只支持单次持续测量")
    payload_shapes = [cfg.shape(name) for name in items]
    token_ceiling = (
        max(s.input_tokens + s.output_tokens for s in payload_shapes) if payload_shapes else None
    )
    return dict(
        model=cfg.target.model,
        model_profile=cfg.target.model_profile,
        preset=args.preset,
        execution=args.command,
        optimization=args.optimize,
        base_url=cfg.target.base_url,
        tokenizer=str(cfg.target.tokenizer_path or "未配置"),
        data_mode=p.data_mode,
        stream=cfg.generation.stream,
        arrival=p.open.arrival,
        traffic=p.open.traffic,
        repetitions=runs,
        seed=cfg.generation.seed,
        success_rate=cfg.slo.success_rate,
        joint_rate=cfg.slo.joint_rate,
        slo={s: cfg.slo.limit(s).model_dump() for s in sorted(items)},
        efforts=cfg.generation.reasoning_effort,
        cache=p.cache_profiles,
        prefix_ratio=p.prefix_ratio,
        workloads=shapes,
        closed=closed,
        open=(rates or "按闭环峰值推导") if no else [],
        limits=dict(
            max_rps=p.open.max_rate,
            max_inflight=p.open.max_inflight,
            max_requests=p.max_requests,
            max_time_s=args.max_time,
            max_point_time_s=p.max_point_seconds,
        ),
        budget=b.model_dump(exclude=set() if args.optimize else {"sustain"}),
        exact_requests=p.exact_requests,
        warmup=p.warmup.model_dump(),
        functional=cfg.functional.suites if args.command == "run" and not args.suite else [],
        datasets=datasets,
        estimate=dict(
            studies=groups,
            initial_points=first,
            scenario_points=points,
            measurement_seconds=None if p.exact_requests else measure,
            estimated_hours=None if p.exact_requests else round(measure / 3600, 3),
            measurement_minutes=None if p.exact_requests else round(measure / 60, 2),
            remaining_budget_seconds=(
                max(0, args.max_time - measure) if args.max_time and not p.exact_requests else None
            ),
            time_budget_seconds=None
            if p.exact_requests
            else dict(
                scan_repeat_quality=scan_seconds,
                sustain=sustain_seconds,
                stability=stability_seconds,
            ),
            minimum_measure_requests=points * b.min_requests
            + tuned * max(0, pressure_requests - b.min_requests),
            quality_requests_per_study=pressure_requests,
            max_tokens_per_text_request=token_ceiling,
            max_admissions_per_point=p.max_requests,
            quality_per_class=(
                max(100, cfg.optimization.quality_per_class)
                if args.profile == "full"
                else min(5, cfg.optimization.quality_per_class)
            )
            if args.optimize and cfg.optimization.quality_check
            else 0,
            nominal_inflight_limit=max([0, *closed, p.open.max_inflight if no else 0]),
            notes=(
                ("自动开环按 8 档。" if calibration else "")
                + ("寻优按每组 3 档复测、一次持续和启用的质量复验。" if args.optimize else "")
                + "测量预算不含预热请求、补样、排空、功能和答题。按请求数执行时不估时。"
                + ("达到总时限将中止，并保留已完成的结果。" if args.max_time else "")
            ),
        ),
        **checks,
    )


def doctor(cfg, args):
    check = resources(cfg, cfg.evaluation.datasets, args.profile == "full" and not args.preset)
    check.update(
        client=runtime(),
        disk_free_gib=round(shutil.disk_usage(args.output_dir.resolve()).free / 2**30, 2),
        capabilities=sorted(cfg.target.capabilities),
        datasets=cfg.evaluation.datasets,
        profile=cfg.target.model_profile,
        model=cfg.target.model,
        exclusive=cfg.target.exclusive,
        local_only=args.local,
    )
    if cfg.target.tokenizer_path and cfg.target.tokenizer_path.is_dir():
        from .workloads import count_prompt, get_tokenizer, settings, user

        try:
            tk = get_tokenizer(cfg)
            check["template_tokens"] = {
                effort: count_prompt(tk, {**settings(cfg, effort), "messages": [user("只回答数字3")]})
                for effort in cfg.generation.reasoning_effort
            }
        except Exception as exc:
            check["errors"].append("本地模板加载失败，请核实分词器文件与信任设置 " + type(exc).__name__)
    return check
