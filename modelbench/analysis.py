"""Pure, reproducible statistics and selection functions. Durations on the wire are seconds."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import fmean, median, pstdev

from . import traffic
from .confidence import upper95
from .monitor import summarize


def distribution(vals):
    ordered = sorted(x for x in vals if x is not None)
    if not ordered:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    return {
        "n": len(ordered),
        "mean": fmean(ordered),
        "max": ordered[-1],
        **{f"p{p}": ordered[math.ceil(p * len(ordered) / 100) - 1] for p in (50, 90, 95, 99)},
    }


def cv(values):
    return pstdev(values) / fmean(values) if values and min(values) > 0 else math.inf


def growing(values):
    return (
        len(values) >= 3
        and None not in values
        and values[-1] - values[0] > max(2, values[0] * 0.15)
        and all(a < b for a, b in zip(values, values[1:]))
    )


def stable(windows, w):
    if len(windows) < 3:
        return False
    last = windows[-3:]
    return (
        all(d["n"] >= w.min_completed for d in last)
        and cv([d["n"] / max(1, d["planned"]) if d.get("planned") is not None else d["rps"] for d in last])
        <= w.throughput_cv
        and cv([d["latency"] for d in last]) <= w.ttft_cv
        and not any(growing([d[k] for d in last]) for k in ("waiting", "active"))
    )


def criteria(cfg, row):
    limit = cfg.slo.limit(row["scenario"])
    checks = {"e2e_ms": limit.p95_e2e_ms}
    if row["stream"]:
        if limit.p95_ttft_ms is not None:
            checks["ttft_ms"] = limit.p95_ttft_ms
        if limit.p95_tpot_ms is not None and row["output_tokens"] != 1:
            checks["tpot_ms"] = limit.p95_tpot_ms
        if limit.p95_visible_ms is not None and row["finish"] != "tool_calls":
            checks["visible_ms"] = limit.p95_visible_ms
    return checks


def slo_stats(cfg, rows):
    actual = defaultdict(list)
    failures = []
    good = 0
    for r in rows:
        checks = criteria(cfg, r)
        r["good"] = not r["error"] and all(r.get(k) is not None and r[k] <= v for k, v in checks.items())
        good += int(r["good"])
        if r["error"]:
            continue
        for k in checks:
            if r.get(k) is None:
                failures.append(k + " 缺失")
            else:
                actual[k].append(r[k])
    rate = sum(not r["error"] for r in rows) / len(rows)
    if rate < cfg.slo.success_rate:
        failures.append("成功率")
    p95 = {}
    for k, samples in actual.items():
        p95[k] = distribution(samples)["p95"]
        if p95[k] > getattr(cfg.slo.limit(rows[0]["scenario"]), "p95_" + k):
            failures.append("P95 " + k)
    if cfg.slo.joint_rate and good / len(rows) < cfg.slo.joint_rate:
        failures.append("联合达标率")
    return dict(
        n=len(rows),
        good=good,
        joint_rate=good / len(rows),
        success_rate=rate,
        success_lower95=1 - upper95(sum(bool(r["error"]) for r in rows), len(rows)),
        p95_n={k: len(v) for k, v in actual.items()},
        p95=p95,
        failures=sorted(set(failures)),
    )


def backlog(rows, start, end, samples):
    # Reconstruct in-flight counts at fixed boundaries, before the drain starts.
    times = [start + (end - start) * i / 12 for i in range(13)]
    import bisect

    starts = sorted(r["start"] for r in rows)
    ends = sorted(r["end"] for r in rows)
    counts = [bisect.bisect_right(starts, t) - bisect.bisect_right(ends, t) for t in times]
    trend = [fmean(counts[1 + i : 5 + i]) for i in (0, 4, 8)]
    queue = []
    for i in (0, 4, 8):
        vals = [s["waiting"] for s in samples if times[i] <= s["t"] < times[i + 4] and "waiting" in s]
        if vals:
            queue.append(fmean(vals))
    return counts, growing(trend) or growing(queue)


def analyze(
    cfg,
    mode,
    load,
    rows,
    start,
    end,
    monitor,
    min_n,
    invalid=(),
    expected=None,
    stage="scan",
    scheduled=None,
):
    cohort = [r for r in rows if r["phase"] == "measure" and start <= r["start"] < end]
    elapsed = max(1e-8, end - start)
    errors = list(invalid)
    violations = []
    if len(cohort) < min_n:
        errors.append(f"样本不足 {len(cohort)}/{min_n}")
    by_scene = defaultdict(list)
    for r in cohort:
        by_scene[r["scenario"]].append(r)
    slo = {s: slo_stats(cfg, group) for s, group in by_scene.items()}
    for name in sorted(set(expected or []) - set(by_scene)):
        errors.append(f"未覆盖 {name}")
    for name, s in slo.items():
        violations.extend(f"{name} {k}" for k in s["failures"])
    ok = [r for r in cohort if not r["error"]]
    if not ok:
        errors.append("无成功请求")
    stats = {
        k: distribution(r[k] for r in ok)
        for k in ("e2e_ms", "ttft_ms", "visible_ms", "tpot_ms", "input_tokens", "output_tokens")
    }
    stats["itl_ms"] = distribution(v for r in ok for v in r["itl_ms"])
    stats["lag_ms"] = distribution(r.get("lag_ms") for r in cohort)
    counts, rising = backlog(rows, start, end, monitor)
    pattern = cfg.performance.open.traffic if mode == "open" else "steady"
    if rising and pattern == "steady":
        violations.append("队列持续增长")
    warnings = []
    if mode == "open":
        target = load * elapsed
        if scheduled is not None:
            if abs(len(cohort) - scheduled) > max(1, scheduled * cfg.performance.open.rate_tolerance):
                errors.append("实际发压数量偏离计划")
            if pattern == "steady" and abs(scheduled - target) > max(
                1, target * cfg.performance.open.rate_tolerance
            ):
                warnings.append("计划到达量偏离名义负载，请增加窗口或复测")
        elif abs(len(cohort) - target) > max(1, target * cfg.performance.open.rate_tolerance):
            errors.append("实际发压速率偏离目标")
    for scene, group in slo.items():
        if min(group["p95_n"].values(), default=0) < 20:
            warnings.append(f"{scene} 部分 P95 有效样本少于 20，最近秩为最大值或无样本")
    if any(s["n"] < 1000 for s in slo.values()):
        warnings.append("单场景样本不足 1000，P99 仅供参考")
    if mode != "closed" and (stats["lag_ms"]["p95"] or 0) > cfg.performance.open.max_lag_ms:
        errors.append("发压调度滞后")
    if any(r.get("token_mismatch") for r in ok):
        errors.append("实际 token 数与配置的长度不一致")
    completed = [r for r in ok if r["end"] <= end]
    in_tps = sum(r["input_tokens"] for r in completed) / elapsed
    out_tps = sum(r["output_tokens"] for r in completed) / elapsed
    cached = [r for r in ok if r.get("cached") is not None]
    cache_total = sum(r["input_tokens"] for r in cached)
    serving = summarize(monitor, start, end)
    if "mtp_acceptance" not in serving:
        reported = [
            r
            for r in ok
            if type(r.get("draft")) is int
            and type(r.get("accepted")) is int
            and 0 <= r["accepted"] <= r["draft"]
        ]
        draft = sum(r["draft"] for r in reported)
        if draft:
            serving["mtp_acceptance"] = sum(r["accepted"] for r in reported) / draft
    count = len(cohort)
    segments = []
    if pattern != "steady":
        segments = traffic.segments(pattern, load, cohort, start, elapsed)
        if any(not s["n"] for s in segments):
            errors.append("分段流量存在无样本窗口")
        if pattern in ("burst", "spike", "recovery"):
            first, last = segments[0], segments[-1]
            if min(first["n"], last["n"]) < 10:
                warnings.append("恢复前后样本不足，无法判断恢复情况")
            elif first["e2e_p50"] and (
                not last["e2e_p50"]
                or last["e2e_p50"] > 1.3 * first["e2e_p50"]
                or last["goodput"] < 0.8 * first["goodput"]
            ):
                violations.append("高压后延迟或有效吞吐未恢复")
    elif stage == "sustain" or cfg.performance.soak:
        # Inspect the sustained run for collapse that a whole-run P95 can hide.
        for i in range(3):
            part = [
                r for r in cohort if start + i * elapsed / 3 <= r["start"] < start + (i + 1) * elapsed / 3
            ]
            successful = [r for r in part if not r["error"]]
            segments.append(
                dict(
                    n=len(part),
                    goodput=sum(r["good"] for r in part) * 3 / elapsed,
                    latency=distribution((r["ttft_ms"] or r["e2e_ms"]) for r in successful)["p50"],
                )
            )
        if min(d["n"] for d in segments) >= 10:
            a, b, c = segments
            if (
                a["goodput"] > b["goodput"] > c["goodput"]
                and c["goodput"] < 0.8 * a["goodput"]
                and (not c["latency"] or a["latency"] and c["latency"] > 1.3 * a["latency"])
            ):
                violations.append("持续复测吞吐下降且延迟上升")
    return dict(
        mode=mode,
        load=load,
        requests=count,
        scheduled=scheduled,
        scheduled_rps=scheduled / elapsed if scheduled is not None else None,
        schedule_delta=count - scheduled if scheduled is not None else None,
        exposure_ratio=count / (elapsed * load) if mode == "open" and pattern == "steady" else None,
        minimum_exposure=1 - cfg.performance.open.rate_tolerance,
        warnings=warnings,
        joint_rate=sum(s["good"] for s in slo.values()) / count if count else 0,
        success_lower95=1 - upper95(count - len(ok), count),
        success=len(ok),
        success_rate=len(ok) / count if count else 0,
        seconds=elapsed,
        window=[start, end],
        drain_s=max([0] + [r["end"] - end for r in cohort]),
        actual_rps=count / elapsed,
        completed_rps=len(completed) / elapsed,
        goodput=sum(s["good"] for s in slo.values()) / elapsed,
        input_tps=in_tps,
        output_tps=out_tps,
        total_tps=out_tps + in_tps,
        per_device_tps=out_tps / cfg.target.device_count if cfg.target.device_count else None,
        inflight=counts,
        peak_inflight=max((r["inflight"] for r in cohort), default=0),
        stats=stats,
        by_scene=slo,
        serving=serving,
        segments=segments,
        traffic=pattern,
        limits={s: cfg.slo.limit(s).model_dump() for s in by_scene},
        cache_hit=sum(r["cached"] for r in cached) / cache_total if cache_total else None,
        cache_coverage=len(cached) / len(ok) if ok else None,
        errors=dict(Counter(r["error"] for r in cohort if r["error"])),
        finishes=dict(Counter(str(r["finish"]) for r in cohort)),
        valid=not errors,
        passed=not errors and not violations,
        reasons=errors + violations,
        p99_advisory=len(ok) < 1000,
    )


def knee(points):
    for a, b, c in zip(points, points[1:], points[2:]):

        def slope(left, right):
            if not left["output_tps"]:
                return math.inf
            return (right["output_tps"] / left["output_tps"] - 1) / (right["load"] / left["load"] - 1)

        if max(slope(a, b), slope(b, c)) < 0.2 and a["ttft"] and c["ttft"] and c["ttft"] >= 1.3 * a["ttft"]:
            return a["load"]


def aggregate(points, required=1):
    groups = defaultdict(list)
    for p in points:
        if p.get("stage", "scan") in ("scan", "refine", "repeat"):
            groups[p["load"]].append(p)
    table = []
    for load, runs in sorted(groups.items()):
        valid = [p for p in runs if p["valid"]]
        if not valid:
            continue

        def mid(k):
            return median(p[k] for p in valid)

        ttfts = [p["stats"]["ttft_ms"]["p95"] for p in valid if p["stats"]["ttft_ms"]["p95"] is not None]
        exposure = [p["exposure_ratio"] for p in valid if p.get("exposure_ratio") is not None]
        supported = not exposure or median(exposure) >= valid[0]["minimum_exposure"]
        table.append(
            dict(
                exposure_supported=supported,
                load=load,
                output_tps=mid("output_tps"),
                goodput=mid("goodput"),
                completed_rps=mid("completed_rps"),
                ttft=median(ttfts) if ttfts else None,
                rounds=len(runs),
                actual_rps=median(p.get("actual_rps", load) for p in valid),
                goodput_range=[min(p["goodput"] for p in valid), max(p["goodput"] for p in valid)],
                goodput_cv=cv([p["goodput"] for p in valid])
                if len(valid) > 1 and min(p["goodput"] for p in valid) > 0
                else None,
                passed=len(runs) >= required and all(p["passed"] for p in runs),
            )
        )
    return table


def select(points, ratio=0.95, required=1):
    table = aggregate(points, required)
    valid = [p for p in table if p["passed"] and p["goodput"] > 0 and p["exposure_supported"]]
    best = max((p["goodput"] for p in valid), default=0)
    candidates = [p["load"] for p in valid if p["goodput"] >= ratio * best]
    cap = max((p["load"] for p in valid), default=None)
    return dict(
        peak=max(table, key=lambda p: p["output_tps"], default=None),
        knee=knee(table),
        capacity=cap,
        conservative=max(
            (p["load"] for p in valid if candidates and p["load"] < candidates[0]), default=None
        ),
        bound_only=cap is not None
        and not any(
            p.get("stage", "scan") in ("scan", "refine", "repeat")
            and p["valid"]
            and not p["passed"]
            and p["load"] > cap
            for p in points
        ),
        best_goodput=best,
        candidates=candidates,
        candidate=next(iter(candidates), None),
        recommended=None,
        table=table,
    )
