"""Durable exports. Reports are read-only views over measured requests and decisions."""

import csv
from collections import Counter
from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader, Undefined, select_autoescape

from .config import Config
from .util import dump, jsonl, read


def number(v, decimals=2):
    if v is None or isinstance(v, Undefined):
        return "—"
    return f"{v:,.{decimals}f}".rstrip("0").rstrip(".") if decimals else f"{v:,.0f}"


def pct(v):
    return "—" if v is None else number(100 * v, 1) + "%"


def page(path, template, **context):
    from importlib.metadata import distribution

    script = distribution("plotly").locate_file("plotly/package_data/plotly.min.js")

    env = Environment(
        loader=FileSystemLoader(Path(__file__).parent / "assets"), autoescape=select_autoescape(["html"])
    )
    env.filters.update(num=number, pct=pct)
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "sort_keys": True}
    view = env.get_template(template).render(plotly=script.read_text(encoding="utf-8"), **context)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(view, encoding="utf-8")


def safe_csv(val):
    if isinstance(val, str) and val.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + val
    return val


def diagnostics(points):
    notes = sorted({msg for p in points for msg in p.get("warnings", [])})
    if any(
        p.get("exposure_ratio") is not None and p["exposure_ratio"] < p["minimum_exposure"] for p in points
    ):
        notes.append("部分开环轮次实际发压速率低于目标容差，请核对实发 RPS。")
    if any(p["errors"].get("reasoning_only") for p in points):
        notes.append("有请求仅返回思考内容，请检查输出上限、思考强度与解析器。")
    if any(p["cache"] == "shared_prefix" and p["cache_hit"] == 0 and p["valid"] for p in points):
        notes.append("共享前缀场景有轮次返回零命中，请核对服务的缓存粒度、模板与统计口径。")
    if any(p.get("input_calibration") == "estimated" for p in points):
        notes.append("未配置本地分词器，输入按字符数近似构造。请以服务返回的实际 token 分布为准。")
    if any(p.get("halt") for p in points):
        notes.append("已触发停止保护，原因见逐轮结果。")
    if any(p["serving"].get("preemptions", 0) > 0 for p in points):
        notes.append("检测到请求抢占，检查 KV 缓存余量与上下文长度。")
    if any(p["serving"].get("waiting_max", 0) > 0 for p in points):
        notes.append("服务出现等待队列，可对照排队时间和首字延迟。")
    if any(p["serving"].get("kv_max", 0) > 0.9 for p in points):
        notes.append("KV 峰值超过 90%，建议结合抢占及卸载量分析。")
    if any(p["serving"].get("restored_blocks", 0) > 0 for p in points):
        notes.append("观测到 CPU 缓存恢复，前缀命中可能影响首字延迟。")
    if any("发压调度滞后" in p["reasons"] for p in points):
        notes.append("发压端未按时送出请求，相关档位已排除。")
    if any("实际发压速率偏离目标" in p["reasons"] for p in points):
        notes.append("实际速率偏离目标，请分别核对随机到达的短窗口波动和客户端调度滞后。")
    if not any(p["serving"].get("samples") for p in points):
        notes.append("未取得服务端监控样本，无法判断服务器内部瓶颈。")
    if points and not notes and all(p["passed"] for p in points):
        notes.append("当前窗口未发现明显的排队、抢占或缓存压力。更高负载尚需独立验证。")
    return notes


def timeline(path, point):
    if not path.exists():
        return []
    start, end = point["window"]
    raw = read(path)
    # Keep one sample per bucket in the self-contained HTML. Raw samples remain on disk.
    selected = [s for s in raw if start <= s["t"] <= end]
    result = []
    prev = {}
    for sample in selected[:: max(1, (len(selected) + 299) // 300)]:
        mtp = None
        if all(k in sample and k in prev for k in ("accepted", "draft")):
            a = sample["accepted"] - prev["accepted"]
            b = sample["draft"] - prev["draft"]
            if b > 0 and 0 <= a <= b:
                mtp = round(100 * a / b, 2)
        result.append(
            [
                round(sample["t"] - start, 3),
                sample.get("running"),
                sample.get("waiting"),
                round(sample["kv"] * 100, 2) if "kv" in sample else None,
                mtp,
            ]
        )
        prev = sample
    return result


def scan_progress(plan, points):
    """Count saved rounds directly, including incomplete studies on deadline."""
    if plan.get("optimization") is not False:
        return None
    expected = plan["estimate"]["scenario_points"]
    valid = sum(p["valid"] for p in points)
    passed = sum(p["passed"] for p in points)
    return dict(
        planned=expected,
        completed=len(points),
        valid=valid,
        passed=passed,
        failed=valid - passed,
        invalid=len(points) - valid,
        missing=max(0, expected - len(points)),
    )


def acceptance(manifest, checks, scores, studies, cfg, progress=None):
    if progress is not None:
        return dict(qualified=False, notes=["固定档测试仅反映已测条件下的表现"])
    notes = []
    if manifest.get("state") != "finished":
        notes.append("运行存在异常、未达标或未完成")
    if manifest.get("command") != "run" or manifest.get("suite"):
        notes.append("未执行综合测试")
    if not checks or not any(c["status"] == "PASS" for c in checks):
        notes.append("缺少功能通过记录")
    if any(c["status"] != "PASS" for c in checks):
        notes.append("功能存在失败或跳过")
    if any(s.get("dataset") == "business" for s in scores) and not cfg.evaluation.business_file:
        notes.append("使用内置业务示例，未验证真实业务题")
    if any(s.get("dataset") == "general_mcq" for s in scores) and not cfg.evaluation.dataset_args.get(
        "general_mcq", {}
    ).get("dataset_id"):
        notes.append("选择题使用内置示例")
    if not scores or not all(s.get("accepted") is True for s in scores):
        notes.append("能力项未全部设置并通过验收线")
    if not studies or not all(s["status"] == "正式推荐" for s in studies):
        notes.append("缺少全部场景的正式负载复验")
    return dict(qualified=not notes, notes=notes)


def generate(root):
    root = Path(root)
    manifest = read(root / "manifest.json")
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    validated = Config.model_validate(cfg)

    def optional(p, default):
        return read(root / p) if (root / p).exists() else default

    env = optional("environment.json", {})
    checks = optional("functional/cases.json", [])
    scores = optional("evaluation/scores.json", [])
    studies = [read(p) for p in sorted(root.glob("optimization/*/selection.json"))]
    points = []
    for path in sorted(root.glob("performance/*/*/*/point.json")):
        if ".interrupted-" in path.parent.name:
            continue
        p = read(path)
        p.setdefault("limits", {s: validated.slo.limit(s).model_dump() for s in p["by_scene"]})
        p.update(key=path.parents[1].name, path=str(path.parent.relative_to(root)))
        points.append(p)
    points.sort(
        key=lambda p: (
            p["key"],
            p["load"],
            ["scan", "refine", "repeat", "sustain", "quality", "replay"].index(p["stage"]),
            p["folder"],
        )
    )
    count = dict(Counter(r["status"] for r in checks))
    plan = optional("plan.json", {})
    progress = scan_progress(plan, points)
    summary = dict(
        plan=plan,
        scan_progress=progress,
        doctor=optional("doctor.json", {}),
        acceptance=acceptance(manifest, checks, scores, studies, validated, progress),
        run=root.name,
        manifest=manifest,
        environment=env,
        counts=count,
        checks=checks,
        scores=scores,
        studies=studies,
        points=points,
        diagnostics=diagnostics(points) if points else [],
    )
    dump(root / "summary.json", summary)
    if "csv" in cfg["report"]["formats"]:
        with (root / "point_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            columns = (
                "key",
                "folder",
                "mode",
                "load",
                "stage",
                "seconds",
                "requests",
                "success",
                "success_rate",
                "scheduled",
                "scheduled_rps",
                "schedule_delta",
                "actual_rps",
                "joint_rate",
                "success_lower95",
                "recovery_after_s",
                "completed_rps",
                "goodput",
                "input_tps",
                "output_tps",
                "total_tps",
                "per_device_tps",
                "peak_inflight",
                "drain_s",
                "cache_hit",
                "valid",
                "passed",
            )
            metrics = (
                "ttft_ms",
                "visible_ms",
                "tpot_ms",
                "itl_ms",
                "e2e_ms",
                "lag_ms",
                "input_tokens",
                "output_tokens",
            )
            percentiles = ("p50", "p90", "p95", "p99")
            writer.writerow([*columns, *(f"{key}_{p}" for key in metrics for p in percentiles), "reasons"])
            for point in points:
                writer.writerow(
                    [
                        *(safe_csv(point.get(k)) for k in columns),
                        *(point["stats"][k][p] for k in metrics for p in percentiles),
                        safe_csv(" | ".join(point["reasons"])),
                    ]
                )
        with (root / "request_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            fields = "id phase scenario turn stream planned start end lag_ms code error finish inflight input_tokens output_tokens cached e2e_ms ttft_ms visible_ms tpot_ms good token_source probe category correct".split()
            writer.writerow(["study", "folder", "load", "stage", *fields])
            for point in points:
                for r in jsonl(root / point["path"] / "requests.jsonl"):
                    writer.writerow(
                        [
                            point["key"],
                            point["folder"],
                            point["load"],
                            point["stage"],
                            *[safe_csv(r.get(k)) for k in fields],
                        ]
                    )
    if "html" in cfg["report"]["formats"]:
        traces = [timeline(root / p["path"] / "monitor.json", p) for p in points]
        page(root / "report.html", "report.html", data=summary, cfg=cfg, traces=traces)
    return summary


def recent_pair(root, names):
    by = {}
    for path in sorted(root.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        m = read(path)
        if (
            m.get("target") not in names
            or m.get("command") not in ("run", "perf", "eval", "tune", "verify")
            or m.get("state") not in ("finished", "issues")
            or not (path.parent / "summary.json").is_file()
        ):
            continue
        key = tuple(m.get(k) for k in ("command", "preset", "profile", "suite", "mode"))
        group = by.setdefault(key, {})
        group.setdefault(m["target"], path.parent)
        if all(n in group for n in names):
            return tuple(group[n] for n in names)
    raise ValueError("两个目标没有可比较的同方案历史结果")


def compare(left, right, output=None):
    a = read(Path(left) / "summary.json")
    b = read(Path(right) / "summary.json")
    configs = [yaml.safe_load((Path(x) / "config.yaml").read_text()) for x in (left, right)]
    mismatch = [
        k
        for k in ("generation", "performance", "slo", "optimization", "quick", "full", "evaluation")
        if configs[0][k] != configs[1][k]
    ]
    if a["manifest"]["profile"] != b["manifest"]["profile"]:
        mismatch.append("profile")
    for k in (
        "model",
        "model_profile",
        "device_count",
        "deployment",
        "max_model_len",
        "capabilities",
        "exclusive",
    ):
        if configs[0]["target"].get(k) != configs[1]["target"].get(k):
            mismatch.append(k)
    for key in (
        "version",
        "preset",
        "client_signature",
        "suite",
        "mode",
        "scenes",
        "input_signature",
        "command",
    ):
        if a["manifest"].get(key) != b["manifest"].get(key):
            mismatch.append(key)

    if any(item["manifest"].get("state") != "finished" for item in (a, b)):
        mismatch.append("运行未通过")

    def keymap(s):
        return {(d["key"], p["load"]): p for d in s["studies"] for p in d["table"]}

    ka, kb = keymap(a), keymap(b)
    rows = []
    for key in sorted(ka.keys() | kb.keys()):
        baseline, current = ka.get(key, {}), kb.get(key, {})
        rows.append(
            dict(
                name=key[0],
                load=key[1],
                left=baseline,
                right=current,
                delta=(current["goodput"] / baseline["goodput"] - 1)
                if not mismatch and current and baseline.get("goodput")
                else None,
            )
        )
    scores = []

    def index(s):
        return {
            (current.get("dataset", ""), current["name"], current["effort"]): current
            for current in s["scores"]
        }

    aa, bb = index(a), index(b)
    for key in sorted(aa.keys() | bb.keys()):
        baseline, current = aa.get(key, {}), bb.get(key, {})
        scores.append(
            dict(
                name=" · ".join(key),
                left=baseline.get("score"),
                right=current.get("score"),
                n1=baseline.get("n"),
                n2=current.get("n"),
            )
        )
    path = Path(output) if output else Path(right) / "comparison.html"
    if path.suffix != ".html" or path.name == "report.html":
        raise ValueError("比较报告需要独立的 .html 文件名")
    page(path, "compare.html", left=a, right=b, rows=rows, scores=scores, diff=mismatch)
    return path.resolve()
