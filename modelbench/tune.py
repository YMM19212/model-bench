"""Independent sweeps, conservative selection, bounded refinement and revalidation."""

from __future__ import annotations

import contextlib
import logging
import math

from .analysis import aggregate, select
from .protocol import client, request
from .quality import baseline, paired, probes
from .util import dump, jsonl, read
from .workloads import Workload


def closed_levels(cfg):
    opts = cfg.performance.closed
    if opts.levels:
        return sorted(set(opts.levels))
    levels = [opts.start]
    while levels[-1] < opts.max_concurrency:
        levels.append(min(opts.max_concurrency, math.ceil(levels[-1] * opts.growth_factor)))
    return levels


def open_levels(cfg, peak):
    opts = cfg.performance.open
    if opts.rates:
        return sorted(set(opts.rates))
    if not peak or peak <= 0:
        return []
    return sorted(
        {
            min(opts.max_rate, max(0.001, round(peak * k, 4)))
            for k in (0.2, 0.4, 0.6, 0.8, 0.9, 1, 1.1, 1.25)
        }
    )


def refine(points, mode, ratio):
    """Split observed pass/fail, 95%-threshold and peak neighborhoods, even with multiple peaks."""
    result = select(points, ratio)
    table = result["table"]
    if not table:
        return
    best = result["best_goodput"] * ratio
    choices = []
    for a, b in zip(table, table[1:]):
        left, right = a["load"], b["load"]
        if right - left <= (1 if mode == "closed" else 0.05 * left):
            continue
        mid = (left + right) // 2 if mode == "closed" else round((left + right) / 2, 6)
        if mid in {p["load"] for p in points} or mid <= left or mid >= right:
            continue
        boundary = a["passed"] != b["passed"]
        threshold = a["passed"] and b["passed"] and (a["goodput"] >= best) != (b["goodput"] >= best)
        near = result["peak"]["load"] in (left, right) or result["knee"] in (left, right)
        if boundary or threshold or near:
            choices.append(((3 if boundary else 2 if threshold else 1), (right - left) / left, mid))
    if choices:
        return max(choices)[2]


def plateau(points):
    recent = [p for p in points if p["valid"] and p["stage"] == "scan"][-4:]
    return len(recent) == 4 and all(
        all(a[k] > 0 and b[k] <= 1.05 * a[k] for k in ("output_tps", "goodput"))
        for a, b in zip(recent, recent[1:])
    )


def scopes(cfg, profile, suite, requested):
    if suite == "long-context":
        return [
            v
            for v in ["128k", "256k", "near_limit"]
            if cfg.target.max_model_len > 1024
            and cfg.shape(v).input_tokens + cfg.shape(v).output_tokens <= cfg.target.max_model_len
        ]
    if suite == "replay":
        if not cfg.performance.trace:
            raise ValueError("请设置 performance.trace")
        return ["replay"]
    available = cfg.performance.workloads
    if requested:
        if set(requested) - set(available):
            raise ValueError("所选场景未包含在 performance.workloads")
        return requested
    if profile == "quick":
        return [s for s in available if s in ("short_chat", "rag", "mixed")] or available
    return available


def selection_scope(cfg, profile, mode, suite, scenes, tune, preview=False):
    names = scopes(cfg, profile, suite, scenes)
    modes = ["closed", "open"] if mode == "both" else [mode] if mode else cfg.performance.modes
    if suite == "replay":
        return names, ["replay"]
    if not names:
        raise ValueError("没有适合当前上下文的场景")
    if "closed" not in modes and "multi_turn" in names:
        if scenes or len(names) == 1:
            raise ValueError("真实多轮对话依赖上一轮返回值，请使用闭环")
        names = [s for s in names if s != "multi_turn"]
    if names == ["multi_turn"]:
        modes = ["closed"]
    manual = ("closed" not in modes or cfg.performance.closed.levels) and (
        "open" not in modes or cfg.performance.open.rates
    )
    if not preview and not cfg.target.exclusive and (tune or not manual):
        raise ValueError("自动寻优需要独占窗口，共享服务请使用 perf 并明确指定各档位")
    return names, modes


class Study:
    def __init__(self, cfg, root, profile, scene, effort, cache, mode):
        self.cfg, self.root, self.profile = cfg, root, profile
        self.scene, self.effort, self.cache, self.mode = scene, effort, cache, mode
        self.key = f"{scene}-{effort}-{cache}-{mode}"
        self.dir = root / "performance" / mode / self.key
        self.optim = root / "optimization" / self.key
        self.budget = getattr(cfg, profile).model_copy()
        self.opt = cfg.optimization
        self.points = []
        self.halt = False
        self.ratio = self.opt.target_ratio
        self.full = profile == "full"
        self.repeats = self.opt.rounds(profile)

    def point(self, load, stage="scan", number=0, budget=None, checks=None):
        from .engine import run_point

        label = str(int(load)) if float(load).is_integer() else str(load)
        folder = self.dir / f"{stage}-{label}-{number}"
        path = folder / "point.json"
        if path.exists():
            result = read(path)
        else:
            if folder.exists():
                i = 0
                while folder.with_name(folder.name + f".interrupted-{i}").exists():
                    i += 1
                folder.rename(folder.with_name(folder.name + f".interrupted-{i}"))
            folder.mkdir(parents=True)
            print(f"  {self.key} · {stage} {load:g} · 第 {number + 1} 轮", flush=True)
            with (
                open(folder / "engine.log", "w", encoding="utf-8") as log,
                contextlib.redirect_stderr(log),
                contextlib.redirect_stdout(log),
            ):
                logging.getLogger("evalscope").setLevel(logging.WARNING)
                result = run_point(
                    self.cfg,
                    folder,
                    self.scene,
                    self.effort,
                    self.cache,
                    self.mode,
                    load,
                    budget or self.budget,
                    stage,
                    checks,
                    self.cfg.generation.seed + number,
                )
            print(
                f"    {result['requests']} 请求  Goodput {result['goodput']:.2f}  "
                f"{result['output_tps']:.1f} tok/s  "
                + ("通过" if result["passed"] else "、".join(result["reasons"])),
                flush=True,
            )
        self.points.append(result)
        if result.get("halt"):
            self.halt = True
        return result

    def warm_scene(self):
        path = self.dir / "scene_warmup.json"
        if not self.cfg.performance.warmup.enabled or path.exists() or self.mode == "replay":
            return True
        work = Workload(self.cfg, self.scene, self.effort, self.cache, [self.scene, "warmup", self.mode])
        from .monitor import wait_idle

        wait_idle(self.cfg)
        with client(self.cfg) as http:
            observed = []
            for name in work.names:
                _, body = work.build(work.mix.index(name) if work.mix else 0)
                r = request(http, self.cfg, body)
                observed.append(dict(scenario=name, seconds=r.end - r.start, usage=r.usage, error=r.error))
                if r.error:
                    dump(self.dir / "scene_warmup_failed.json", observed)
                    print(f"{name} 场景预热失败，{r.error}")
                    self.halt = r.code in (0, 401, 403, 404, 429) or r.code >= 500
                    return False
            dump(path, observed)
        return True

    def repeat(self):
        # A new point may become optimal after a noisy winner fails confirmation.
        while not self.halt:
            table = aggregate(self.points)
            passed = [p for p in table if p["passed"]]
            if not passed:
                break
            decision = select(self.points, self.ratio)
            keys = {
                decision["candidate"],
                decision["capacity"],
                max(passed, key=lambda p: p["goodput"])["load"],
            }
            loads = [p["load"] for p in table]
            selected = set()
            for load in keys:
                if load in loads:
                    i = loads.index(load)
                    selected.update(loads[max(0, i - 1) : i + 2])
            pending = [p for p in table if p["load"] in selected and p["rounds"] < self.repeats]
            if not pending:
                break
            for point in pending:
                self.point(point["load"], "repeat", point["rounds"])
                if self.halt:
                    break

    def confirm(self, decision):
        decision["checks"] = []
        if not self.cfg.target.exclusive:
            decision["status"] = "共享窗口，仅供观察"
            return
        if self.halt:
            decision["status"] = "触发停止保护，未复验"
            return
        if not decision["candidates"]:
            decision["status"] = "未找到达标负载"
            return
        initial = decision["candidate"]
        options = decision["candidates"] + sorted(
            (p["load"] for p in decision["table"] if p["passed"] and p["load"] < initial), reverse=True
        )
        for load in options:
            sustained = self.budget.model_copy(update={"duration": self.budget.sustain})
            p = self.point(load, "sustain", budget=sustained)
            detail = {"load": load, "sustained": p["passed"], "quality": {}}
            decision["checks"].append(detail)
            if self.halt:
                break
            if not p["passed"]:
                continue
            if self.opt.quality_check:
                minimum = (
                    max(100, self.opt.quality_per_class)
                    if self.full
                    else min(self.opt.quality_per_class, 5)
                )
                turns = self.cfg.performance.turns if self.scene == "multi_turn" else 1
                cases = probes(self.cfg, minimum, self.effort, self.scene, stride=max(4, turns))
                count = (len(cases) - 1) * cases[0]["stride"] + turns
                if count > self.cfg.performance.max_requests:
                    detail["note"] = "请求上限不足以覆盖配对题"
                    continue
                base = baseline(self.cfg, self.optim, cases)
                budget = self.budget.model_copy(
                    update={"min_requests": max(count, self.budget.min_requests)}
                )
                test = self.point(load, "quality", budget=budget, checks=cases)
                rows = list(jsonl(self.dir / test["folder"] / "requests.jsonl"))
                detail["quality"] = paired(
                    cases,
                    base,
                    rows,
                    self.opt.max_quality_drop_pp,
                    minimum,
                    self.opt.quality_floor,
                    self.full,
                )
                if self.halt:
                    break
                if not test["passed"] or not all(v["status"] == "pass" for v in detail["quality"].values()):
                    detail["note"] = "质量或混合负载复验未通过"
                    continue
            if load not in decision["candidates"]:
                decision["fallback"] = load
                decision["status"] = "降档可用，未达到目标比例"
                return
            if (
                self.full
                and self.mode == "open"
                and p["actual_rps"] < load * (1 - self.cfg.performance.open.rate_tolerance)
            ):
                detail["note"] = "持续复测实际负载不足"
                continue
            if self.full and not (
                self.budget.duration >= 180
                and self.budget.min_requests >= 200
                and self.budget.sustain >= 1800
                and self.cfg.performance.warmup.enabled
                and self.cfg.performance.warmup.adaptive
                and self.cfg.performance.warmup.exclude_overlap
                and self.cfg.target.tokenizer_path
                and self.opt.quality_check
            ):
                decision["status"] = "正式验收条件不完整，仅保留候选"
                return
            decision["recommended"] = load
            decision["status"] = "正式推荐" if self.full else "快测候选，待正式验收"
            if not self.opt.quality_check:
                decision["status"] = "仅性能通过，质量未验证"
            return
        decision["status"] = "触发停止保护" if self.halt else "复验未通过或样本不足"

    def run(self, levels, tune):
        ready = self.warm_scene()
        rounds = 1 if tune or self.mode == "replay" else self.cfg.performance.scan_repetitions
        for load in levels if ready else []:
            self.point(load, "replay" if self.mode == "replay" else "scan")
            for number in range(1, rounds):
                if self.halt:
                    break
                self.point(load, "repeat", number)
            if self.halt or (tune and plateau(self.points) and self.mode == "closed"):
                break
        if tune and self.mode != "replay":
            for _ in range(self.opt.max_refinements):
                if self.halt:
                    break
                level = refine(self.points, self.mode, self.ratio)
                if level is None:
                    break
                self.point(level, "refine")
            self.repeat()
        if tune:
            decision = select(self.points, self.ratio, self.repeats)
        else:
            table = aggregate(self.points, rounds)
            # Keep the largest passing observation for existing JSON consumers.
            eligible = [
                r["load"] for r in table if r["passed"] and r["goodput"] > 0 and r["exposure_supported"]
            ]
            decision = dict(
                table=table,
                recommended=None,
                capacity=max(eligible, default=None),
                all_passed=ready
                and len(self.points) == len(levels) * rounds
                and all(p["passed"] for p in self.points),
            )
        if (
            self.mode == "open"
            and self.cfg.performance.open.traffic != "steady"
            or self.cfg.performance.soak
        ):
            decision.update(
                capacity=None, conservative=None, candidate=None, candidates=[], bound_only=False, knee=None
            )
            decision["status"] = "稳定性测试" if self.cfg.performance.soak else "分段流量，仅报告实测"
        elif not ready:
            decision["status"] = "场景预热失败"
        elif self.mode == "replay":
            decision["replay_passed"] = bool(self.points and self.points[0]["passed"])
            decision["status"] = "按时间戳回放通过" if decision["replay_passed"] else "按时间戳回放未通过"
        elif tune:
            self.confirm(decision)
        else:
            decision["status"] = "触发保护，已停发" if self.halt else "固定档实测"
        decision.update(
            key=self.key,
            mode=self.mode,
            effort=self.effort,
            scene=self.scene,
            cache=self.cache,
            ratio=self.ratio if tune else None,
            stopped=self.halt,
        )
        dump(self.optim / "selection.json", decision)
        return decision


def run_matrix(cfg, root, profile, mode, suite, scenes, tune):
    names, modes = selection_scope(cfg, profile, mode, suite, scenes, tune)
    results = []
    for scene in names:
        if scene == "replay":
            study = Study(cfg, root, profile, scene, "recorded", "recorded", "replay")
            results.append(study.run([cfg.performance.trace_speed], False))
            continue
        for effort in cfg.generation.reasoning_effort:
            for cache in cfg.performance.cache_profiles:
                peak = None
                if "closed" in modes:
                    closed = Study(cfg, root, profile, scene, effort, cache, "closed")
                    decision = closed.run(closed_levels(cfg), tune)
                    results.append(decision)
                    peak = max((p["completed_rps"] for p in decision["table"]), default=None)
                    if closed.halt:
                        return results
                if "open" in modes and scene != "multi_turn":
                    if not peak and not cfg.performance.open.rates and "closed" not in modes:
                        calib = Study(cfg, root, profile, scene, effort, cache, "closed")
                        result = calib.run(closed_levels(cfg), False)
                        result["calibration"] = True
                        results.append(result)
                        if calib.halt:
                            return results
                        peak = max((p["completed_rps"] for p in result["table"]), default=None)
                    rates = open_levels(cfg, peak)
                    if not rates:
                        raise RuntimeError("未取得有效闭环速率，无法自动开环")
                    op = Study(cfg, root, profile, scene, effort, cache, "open")
                    results.append(op.run(rates, tune))
                    if op.halt:
                        return results
    return results
