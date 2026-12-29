"""ModelBench CLI."""

import hashlib
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import yaml
from pydantic import ValidationError

from . import planning, presets, targets
from .options import parse_args, resolve
from .util import dump, fingerprint, read, snapshot
from .verify import check, verify


def directory(args, cfg, signature):
    manifest = dict(
        command=args.command,
        target=args.selected_target,
        profile=args.profile,
        signature=signature,
        created=datetime.now().astimezone().isoformat(timespec="seconds"),
    )
    if args.resume:
        root = args.resume.resolve()
        manifest = read(root / "manifest.json")
        if manifest["signature"] != signature:
            raise ValueError("配置或执行参数与原有任务不同，无法续测")
        manifest.pop("error", None)
    else:
        root = args.output_dir.resolve() / (
            datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + cfg.name + "-" + uuid4().hex[:6]
        )
        root.mkdir(parents=True, mode=0o700)
        dump(root / "config.yaml", snapshot(cfg))
    manifest["state"] = "running"
    dump(root / "manifest.json", manifest)
    return root, manifest


def input_state(cfg, perf, include_eval, suite):
    files = []
    if perf:
        files.append(cfg.performance.trace if suite == "replay" else cfg.performance.corpus)
    if perf and cfg.optimization.business_probes and not include_eval:
        files.append(cfg.evaluation.business_file)
    if include_eval:
        if "business" in cfg.evaluation.datasets:
            files.append(cfg.evaluation.business_file or planning.ASSETS / "business.jsonl")
        if "general_mcq" in cfg.evaluation.datasets and "dataset_id" not in cfg.evaluation.dataset_args.get(
            "general_mcq", {}
        ):
            files.append(planning.ASSETS / "mcq")
        if cfg.evaluation.offline:
            files.extend(
                Path(opts["dataset_id"])
                for name, opts in cfg.evaluation.dataset_args.items()
                if "dataset_id" in opts and name in cfg.evaluation.datasets
            )
    if cfg.target.tokenizer_path:
        files.extend(
            p
            for p in cfg.target.tokenizer_path.glob("*")
            if p.is_file() and p.suffix in (".json", ".py", ".tiktoken", ".txt", ".model", ".jinja")
        )
    state = []
    for path in (p for p in files if p):
        if not path.exists():
            state.append((str(path), "missing"))
            continue
        for item in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if item.is_file() and "__pycache__" not in item.parts:
                with item.open("rb") as stream:
                    state.append(
                        (
                            str(item.relative_to(path)) if path.is_dir() else item.name,
                            hashlib.file_digest(stream, "sha256").hexdigest(),
                        )
                    )
    return fingerprint(state)


def report_path(root):
    return (root / ("report.html" if (root / "report.html").exists() else "summary.json")).resolve()


class Deadline(BaseException):
    pass


def expired(*_):
    raise Deadline()


def execute(args):
    from .report import compare, generate

    if args.command == "target":
        targets.manage(args)
        return 0
    if args.command == "list":
        targets.listing(args.kind, presets.PRESETS)
        return 0
    if args.command == "history" or args.command == "report" and args.latest:
        results = Path(os.getenv("MODELBENCH_OUTPUT_DIR", "results"))
        latest = sorted(results.glob("*/manifest.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        if args.command == "history":
            for file in latest[: args.limit]:
                m = read(file)
                print(m.get("state"), m.get("preset") or m.get("profile"), file.parent)
            return 0
        if not latest or args.directory:
            raise ValueError("请确认有历史记录，--latest 不能同时指定目录")
        args.directory = latest[0].parent
    if args.command == "compare":
        if args.targets:
            if len(args.targets) != 2 or args.left or args.right:
                raise ValueError("请用 --targets 选择两个不同的目标，或传入两个运行目录")
            from .report import recent_pair

            args.left, args.right = recent_pair(
                Path(os.getenv("MODELBENCH_OUTPUT_DIR", "results")), args.targets
            )
        if not args.left or not args.right:
            raise ValueError("需要两个运行目录或 --targets")
        print(compare(args.left, args.right, args.output))
        return 0
    if args.command == "report":
        if not args.directory:
            raise ValueError("需要运行目录或 --latest")
        generate(args.directory)
        print(report_path(args.directory))
        return 0
    cfg = resolve(args)
    from .tune import run_matrix, selection_scope

    plan = None

    perf = args.command in ("run", "perf", "tune")
    suite = getattr(args, "suite", None)
    scenes = getattr(args, "scene", None)
    mode = getattr(args, "mode", None)
    if perf and args.preset and not scenes:
        scenes = cfg.performance.workloads
    if suite and scenes or suite == "replay" and mode == "closed":
        raise ValueError("套件和单独场景不能混用，回放只支持开环")
    if suite == "long-context" and (
        args.concurrency
        and max(args.concurrency) > 4
        or args.max_concurrency
        and args.max_concurrency > 4
        or args.max_inflight
        and args.max_inflight > 8
    ):
        raise ValueError("超长专项最多 4 并发、8 在途")
    if suite == "long-context":
        cfg.performance.warmup.max_seconds = max(cfg.performance.warmup.max_seconds, 900)
        cfg.performance.warmup.min_completed = 2
        cfg.performance.warmup.min_requests = 2
        cfg.performance.closed.max_concurrency = min(cfg.performance.closed.max_concurrency, 4)
        cfg.performance.closed.start = min(
            cfg.performance.closed.start, cfg.performance.closed.max_concurrency
        )
        cfg.performance.closed.levels = [v for v in cfg.performance.closed.levels if v <= 4]
        cfg.performance.open.max_inflight = min(cfg.performance.open.max_inflight, 8)
    if perf:
        names, selected = selection_scope(
            cfg,
            args.profile,
            mode,
            suite,
            scenes,
            args.optimize and suite != "replay",
            preview=args.dry_run,
        )
        print("场景", ", ".join(names), "· 模式", "/".join(selected), "· 方案", args.preset or args.profile)
        if suite == "replay":
            from .workloads import load_trace

            trace = load_trace(cfg)
            plan = dict(
                model=cfg.target.model,
                requests=len(trace),
                last_offset_s=trace[-1][0],
                trace_speed=cfg.performance.trace_speed,
                max_inflight=cfg.performance.open.max_inflight,
            )
        else:
            plan = planning.plan(cfg, args, names, selected)
        if args.dry_run:
            print(yaml.safe_dump(plan, allow_unicode=True, sort_keys=False))
            return 0
        if plan.get("errors"):
            raise ValueError("、".join(plan["errors"]))
        if plan.get("estimate"):
            est = plan["estimate"]
            print(
                "计划",
                est["studies"],
                "组 · 首轮",
                est["initial_points"],
                "档 · 估计测量秒数",
                est["measurement_seconds"] or "按请求数",
            )
            if args.max_time:
                print(f"本次预检和测试共限时 {args.max_time:g} 秒，到时保留已完成的测量")
        for w in plan.get("warnings", []):
            print("提示", w)
    include_eval = args.command in ("eval", "run") and suite != "replay"
    state = input_state(cfg, perf, include_eval, suite)
    runtime = planning.runtime()
    signature = fingerprint(
        [
            snapshot(cfg),
            args.command,
            args.profile,
            args.preset,
            suite,
            scenes,
            mode,
            state,
            runtime["identity"],
        ]
    )
    root, manifest = directory(args, cfg, signature)
    manifest.update(
        input_signature=state,
        preset=args.preset,
        client_signature=runtime["identity"],
        version=runtime["modelbench"],
        suite=suite,
        scenes=scenes,
        mode=mode,
    )
    print(f"结果目录 {root}", flush=True)
    status = 0
    t = time.perf_counter()
    timer = getattr(args, "max_time", None)
    if timer and not hasattr(signal, "setitimer"):
        raise ValueError("此系统不支持 --max-time，请使用 Linux 镜像")
    try:
        if timer:
            old = signal.signal(signal.SIGALRM, expired)
            signal.setitimer(signal.ITIMER_REAL, timer)
        if plan:
            dump(root / "plan.json", plan)
        if args.command == "doctor":
            diag = planning.doctor(cfg, args)
            print(yaml.safe_dump(diag, allow_unicode=True, sort_keys=False))
            dump(root / "doctor.json", diag)
            if diag["errors"] or args.local:
                manifest["state"] = "issues" if diag["errors"] else "finished"
                dump(
                    root / "environment.json", dict(client=runtime, model=cfg.target.model, local_only=True)
                )
                return 1 if diag["errors"] else 0
        env = check(cfg)
        env.update(client=runtime, input_signature=state)
        if args.command == "doctor":
            env["doctor"] = diag
            if cfg.target.hardware_url and not env["hardware_observed"]:
                print("硬件监控未返回可用 DCGM 指标")
                status = 1
            if cfg.target.metrics_url and not env["metrics_available"]:
                status = 1
                print("监控地址未返回可用指标")
            print(yaml.safe_dump(env["efforts"], allow_unicode=True))
        dump(root / "environment.json", env)
        print(
            f"模型 {env['model']} · 首次请求 {env['first_request_ms']:.0f} ms · 监控 {len(env['metrics_available'])} 项",
            flush=True,
        )
        if not env["chat_ok"]:
            raise RuntimeError(f"推理预检失败，{env['chat_error']}")
        if args.command in ("check", "doctor") and (
            env.get("tokenizer_match") is False
            or ("usage" in cfg.target.capabilities and any(not t["usage"] for t in env["efforts"].values()))
        ):
            status = 1
            print("计量预检未通过，请核对 usage 和分词器配置", flush=True)
        if perf and suite != "replay" and env.get("tokenizer_match") is False:
            raise RuntimeError("本地分词与服务计数不一致，已停止压测")
        if (
            perf
            and suite != "replay"
            and (args.input or args.output or args.profile == "full" and args.optimize)
            and not all(v.get("tokenizer_match") is True for v in env["efforts"].values())
        ):
            raise RuntimeError("缺少服务 usage 或模板计量未校准")
        if args.command in ("verify", "run") and not suite:
            path = root / "functional" / "cases.json"
            rows = (
                read(path)
                if path.exists() and (root / "functional" / "done.json").exists()
                else verify(cfg, path, args.profile == "quick")
            )
            dump(root / "functional" / "done.json", {"complete": True})
            bad = [row for row in rows if row["status"] in ("FAIL", "ERROR")]
            print("接口用例", len(rows), "项，异常", len(bad), "项", flush=True)
            skipped = sum(row["status"] == "SKIP" for row in rows)
            print("实际执行", len(rows) - skipped, "项，跳过", skipped, "项")
            if bad or skipped == len(rows) or getattr(args, "functional_suites", None) and skipped:
                status = 1
        if include_eval:
            from .evaluate import evaluate

            scores = evaluate(cfg, root / "evaluation", args.profile, long_context=suite == "long-context")
            if not scores or any(row["status"] != "OK" or row.get("accepted") is False for row in scores):
                status = 1
        if perf:
            selections = run_matrix(
                cfg, root, args.profile, mode, suite, scenes, args.optimize and suite != "replay"
            )
            if not selections or any(
                d["stopped"]
                or d.get("replay_passed") is False
                or (d["mode"] != "replay" and not d["table"])
                or (args.preset == "full" and not d["all_passed"])
                or (
                    d["mode"] != "replay" and not args.optimize and not any(p["passed"] for p in d["table"])
                )
                or (
                    d["mode"] != "replay"
                    and args.optimize
                    and not d.get("calibration")
                    and d["recommended"] is None
                )
                for d in selections
            ):
                status = 1
        manifest["state"] = "issues" if status else "finished"
    except Deadline:
        manifest.update(state="interrupted", error="达到总时限")
        status = 124
        print("达到总时限，复用原命令并添加 --resume", root, "可续测", flush=True)
    except KeyboardInterrupt:
        manifest["state"] = "interrupted"
        status = 130
    except Exception as e:
        manifest["state"] = "error"
        manifest["error"] = type(e).__name__
        raise
    finally:
        if timer:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
        manifest["last_elapsed_s"] = round(time.perf_counter() - t, 3)
        dump(root / "manifest.json", manifest)
        summary = generate(root)
        if progress := summary.get("scan_progress"):
            print(
                f"性能测量 {progress['completed']}/{progress['planned']} 轮 · 达标 {progress['passed']} · "
                f"未达标 {progress['failed']} · 无效 {progress['invalid']} · 本次耗时 {manifest['last_elapsed_s']:g} 秒",
                flush=True,
            )
        print(f"报告 {report_path(root)}", flush=True)
    return status


def main():
    args = parse_args(sys.argv[1:])
    try:
        return execute(args)
    except ValidationError as exc:
        for err in exc.errors(include_input=False, include_url=False):
            print(".".join(map(str, err["loc"])), err["msg"], file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        print(f"执行失败 · {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"执行失败 · {type(exc).__name__}，请检查配置、运行目录及依赖版本", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
