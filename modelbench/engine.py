"""Version-pinned EvalScope adapter.

Use the same strategies, HTTP connector, SQLite consumer and summary code as evalscope perf.
An independent clock supervises each strategy so dynamic windows never throttle an open loop.
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import time
from bisect import bisect_left
from statistics import median

import aiohttp
from evalscope.perf.arguments import Arguments
from evalscope.perf.core.http_client import AioHttpClient
from evalscope.perf.core.pipeline import run_benchmark_pipeline
from evalscope.perf.core.strategies import ClosedLoopStrategy, MultiTurnStrategy, OpenLoopStrategy
from evalscope.perf.plugin.api.default_api import StreamedResponseHandler
from evalscope.perf.plugin.api.openai_api import OpenaiPlugin
from evalscope.perf.plugin.datasets.base import Turn
from evalscope.perf.plugin.registry import register_api
from evalscope.perf.utils.benchmark_util import BenchmarkData
from evalscope.perf.utils.body_meta import BODY_META_ARRIVAL_OFFSET
from evalscope.perf.utils.db_util import summary_result

from . import traffic
from .analysis import analyze, stable
from .monitor import Monitor, wait_idle
from .protocol import ProtocolError, Reply, require
from .util import dump
from .workloads import Workload, count_prompt, load_trace, plan_offsets, user


async def perform(session, url, headers, body, timeout):
    r = Reply(time.perf_counter(), body.get("stream", False))
    try:
        deadline = aiohttp.ClientTimeout(total=timeout, ceil_threshold=math.inf)
        async with session.post(
            url, headers=headers, json=body, allow_redirects=False, timeout=deadline
        ) as response:
            r.code = response.status
            if r.code == 200 and r.stream:
                require(response.content_type == "text/event-stream", "invalid_stream_type")
                handler = StreamedResponseHandler()
                async for data in response.content.iter_any():
                    for payload in handler.add_chunk(data):
                        r.push(payload.removeprefix("data:").strip())
            elif r.code == 200:
                r.push(await response.json(content_type=None))
            else:
                await response.read()
    except ProtocolError as e:
        r.error = str(e)
    except asyncio.TimeoutError:
        r.error = "timeout"
    except (aiohttp.ClientError, ValueError, TypeError, KeyError, AttributeError) as e:
        r.error = type(e).__name__
    r.complete()
    return r


class Clock:
    def __init__(self, cfg, mode, load, budget, monitor, minimum_warm, trace=False):
        self.cfg, self.mode, self.load = cfg, mode, load
        self.budget, self.monitor = budget, monitor
        self.w = cfg.performance.warmup
        self.minimum_warm = minimum_warm
        self.active = self.sent = self.finished_warm = self.measured = 0
        self.rows = []
        self.windows = []
        self.reason = None
        self.anchor = self.start = self.end = self.first = self.observe = None
        self.trace = trace
        self.measure_span = budget.duration
        self.max_span = max(budget.duration, cfg.performance.max_point_seconds)
        self.last_error_check = None
        self.bad_windows = 0
        self.cut = 0
        self.running = True
        self.fatal = None
        self.offsets = []
        self.next_progress = 0
        self.exact = cfg.performance.exact_requests
        self.pattern = mode == "open" and cfg.performance.open.traffic != "steady"
        self.error_cut = 0

    def stop(self, now, reason=None):
        if self.running:
            self.running = False
            self.end = now
            self.reason = reason

    def tick(self, now):
        if not self.running or self.first is None:
            return
        w = self.w
        interval = self.cfg.performance.progress_interval
        if interval and now >= self.next_progress and sys.__stderr__:
            self.next_progress = now + interval
            label = "测量" if self.start is not None else "预热"
            print(
                f"    {label} {now - (self.start or self.first):.1f}s · 测量发出 {self.measured} · 总完成 {len(self.rows)} · 在途 {self.active}",
                file=sys.__stderr__,
                flush=True,
            )
        opt = self.cfg.optimization
        if not self.trace and self.start is None and now - self.first >= w.max_seconds and w.enabled:
            self.stop(now, "预热超时，未达到稳态")
            return
        if self.last_error_check is not None and now - self.last_error_check >= opt.error_window:
            window = [r for r in self.rows[self.error_cut :] if self.last_error_check <= r["end"] < now]
            self.error_cut = len(self.rows)
            rate = sum(bool(r["error"]) for r in window) / len(window) if window else 0
            self.bad_windows = self.bad_windows + 1 if rate > opt.stop_error_fraction else 0
            self.last_error_check = now
            if self.bad_windows >= 2:
                self.stop(now, "连续两个窗口失败率超限")
                return
        if self.observe is not None and self.start is None and now - self.observe >= w.window:
            group = [r for r in self.rows[self.cut :] if not r["error"] and self.observe <= r["end"] < now]
            if len(group) >= w.min_completed:
                q = [
                    s["waiting"] for s in self.monitor.samples if s["t"] >= self.observe and "waiting" in s
                ]
                planned = None
                if (
                    self.mode == "open"
                    and self.anchor is not None
                    and self.cfg.performance.open.arrival == "poisson"
                ):
                    planned = bisect_left(self.offsets, now - self.anchor) - bisect_left(
                        self.offsets, self.observe - self.anchor
                    )
                self.windows.append(
                    dict(
                        n=len(group),
                        planned=planned,
                        seconds=now - self.observe,
                        rps=len(group) / (now - self.observe),
                        latency=median(r["ttft_ms"] or r["e2e_ms"] for r in group),
                        active=self.active,
                        waiting=median(q) if q else None,
                    )
                )
                self.cut = len(self.rows)
                self.observe = now
                if stable(self.windows, w):
                    self.start = now
        if self.start is not None and not self.trace:
            elapsed = now - self.start
            if self.pattern and elapsed >= self.measure_span:
                self.stop(self.start + self.measure_span)
            elif self.exact and self.measured >= self.exact:
                self.stop(now)
            elif (
                not self.exact
                and elapsed >= self.measure_span
                and self.measured >= self.budget.min_requests
            ):
                self.stop(now)
            elif elapsed >= self.max_span:
                self.stop(now, "达到测量时间上限，样本不足")

    def begin(self, now, warm):
        if self.first is None:
            self.first = self.last_error_check = now
        self.tick(now)
        if not self.running:
            return None
        if self.mode != "closed" and self.active >= self.cfg.performance.open.max_inflight:
            self.stop(now, "在途请求达到保护上限")
            return None
        if self.sent >= self.cfg.performance.max_requests:
            self.stop(now, "达到请求数量上限")
            return None
        self.sent += 1
        self.active += 1
        if warm:
            return "warmup"
        if self.w.enabled and self.w.exclude_overlap and self.finished_warm < self.minimum_warm:
            return "transition"
        if self.observe is None:
            self.observe = now
            if not (self.w.enabled and self.w.adaptive) or self.trace:
                self.start = now
        if self.start is None:
            return "stabilize"
        self.measured += 1
        return "measure"


class MeasurementQueue(asyncio.Queue):
    async def put(self, item):
        if getattr(item, "skipped", False):
            return
        # EvalScope tags native warm-ups and overlap after client.post returns.
        if getattr(item, "mb_phase", None) in ("stabilize", "warmup"):
            item.is_warmup = True
        if getattr(item, "mb_phase", None) == "transition":
            if not self.transitions:
                item.is_warmup = True
            else:
                item.is_transition = True
        await super().put(item)


@register_api("modelbench")
class MeasuredChat(OpenaiPlugin):
    def __init__(self, args, cfg, clock, work, trace, probes):
        super().__init__(args)
        self.cfg, self.clock, self.work, self.trace, self.probes = cfg, clock, work, trace, probes
        self.probe_index = 0
        self.multi = work is not None and work.scene == "multi_turn"
        self.next_index = 0

    def build_request(self, messages, param=None):
        if self.multi:
            return {"history": messages, "index": self.next_index}
        return messages

    async def process_request(self, session, url, headers, body):
        c = self.clock
        index = body["index"]
        offset = body.get("offset")
        if self.multi:
            self.next_index += 1
            warm = body["history"][0].get("_warm", False)
        else:
            warm = body.get("warm", False)
        now = time.perf_counter()
        if c.anchor is None and offset is not None and not warm:
            c.anchor = now - offset
        if (
            offset is not None
            and not warm
            and not self.trace
            and not c.exact
            and c.start is not None
            and c.measured >= c.budget.min_requests
            and c.anchor + offset >= c.start + c.measure_span - 1e-6
            and now >= c.start + c.measure_span - 0.001
        ):
            c.stop(max(c.start + c.measure_span, now))
        phase = c.begin(now, warm)
        if not phase:
            # Hand control back to the supervisor. No queued request is sent after cutoff.
            await asyncio.sleep(0.025)
            skipped = BenchmarkData()
            skipped.skipped = True
            return skipped
        active = c.active
        try:
            if not self.multi and not self.trace:
                # Align measured request sets even when adaptive warm-up lengths differ.
                index = c.measured - 1 if phase == "measure" else index + self.cfg.performance.max_requests
            scenario, wire = self.payload(body, index)
            probe = None
            # A probe must never replace a turn whose reply is needed as dialogue history.
            eligible = not self.multi or len(wire["messages"]) == 2 * self.cfg.performance.turns - 1
            if (
                phase == "measure"
                and self.probe_index < len(self.probes)
                and eligible
                and c.measured >= 1 + self.probe_index * self.probes[0]["stride"]
            ):
                probe = self.probes[self.probe_index]
                self.probe_index += 1
                wire = probe["body"]
            r = await perform(session, url, headers, wire, self.cfg.target.timeout)
            planned = c.anchor + offset if offset is not None and not warm else None
            row, data = self.record(scenario, wire, r, phase, active, planned, index, probe)
            c.rows.append(row)
            if warm and (
                not self.multi or len(body["history"]) >= 2 * self.cfg.performance.turns - 1 or r.error
            ):
                c.finished_warm += 1
            if r.error and (
                r.code in (401, 403, 404) or (len(c.rows) >= 3 and all(x["error"] for x in c.rows[-3:]))
            ):
                c.stop(r.end, "接口连续失败或不可用")
            return data
        except Exception as exc:
            c.fatal = exc
            c.stop(time.perf_counter(), "客户端采集错误")
            raise
        finally:
            c.active -= 1

    def payload(self, body, index):
        if self.trace:
            return self.trace[index][1:]
        if self.multi:
            history = [dict(m) for m in body["history"]]
            first = history[0]
            idx = first.pop("_index")
            first.pop("_warm", None)
            _, wire = self.work.build(idx)
            history[0] = wire["messages"][0]
            wire["messages"] = history
            return "multi_turn", wire
        return self.work.build(index)

    def record(self, scenario, wire, r, phase, active, planned, index, probe):
        tk = self.work.tk if self.work else None
        inp = r.usage.get("prompt_tokens")
        out = r.usage.get("completion_tokens")
        source = "usage"
        if not r.error and (inp is None or out is None):
            if tk and scenario != "vision" and not r.calls:
                inp = count_prompt(tk, wire)
                out = len(tk.encode(r.reasoning + r.text, add_special_tokens=False))
                source = "tokenizer"
            else:
                r.error = "missing_usage"
        if not r.error and (
            type(inp) is not int
            or type(out) is not int
            or inp < 0
            or out <= 0
            or (source == "usage" and "total_tokens" in r.usage and not r.valid_usage())
        ):
            r.error = "invalid_usage"
        if not r.error and r.stream and r.first is None:
            r.error = "missing_ttft"
        cached = (r.usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if type(cached) is not int or cached < 0:
            cached = None
        if r.error:
            # Keep well-formed reported usage for diagnosing truncated reasoning. Failure
            # counts are always excluded from success throughput and token distributions.
            if not r.valid_usage():
                inp = out = cached = None
        duration = r.end - r.start
        first = r.first - r.start if r.first is not None else None
        request_id = f"mb-{index}"
        data = BenchmarkData(
            request_id=request_id,
            request=json.dumps({"scenario": scenario, "max_tokens": wire.get("max_tokens")}),
            start_time=r.start,
            completed_time=r.end,
            success=not r.error,
            is_stream=r.stream,
            query_latency=duration,
            first_chunk_latency=first if first is not None else duration,
            inter_chunk_latency=r.intervals,
            prompt_tokens=inp,
            completion_tokens=out,
            real_cached_tokens=cached,
            status_code=r.code,
            error=r.error,
            generated_text=r.text if self.multi else "",
            response_messages=[{"finish_reason": r.finish, "usage": r.usage, "error": r.error}],
        )
        data.mb_phase = phase
        mismatch = False
        if self.work and not probe and not r.error:
            mismatch = (self.cfg.performance.data_mode == "fixed" and out != wire["max_tokens"]) or (
                self.work.tk is not None
                and (not self.multi or len(wire["messages"]) == 1)
                and scenario != "vision"
                and inp != self.cfg.shape(scenario).input_tokens
            )
        row = dict(
            id=request_id,
            phase=phase,
            scenario=scenario,
            stream=r.stream,
            planned=planned,
            start=r.start,
            end=r.end,
            lag_ms=max(0, (r.start - planned) * 1000) if planned is not None else None,
            code=r.code,
            error=r.error,
            finish=r.finish,
            inflight=active,
            token_source=source,
            token_mismatch=mismatch,
            input_tokens=inp,
            output_tokens=out,
            cached=cached,
            e2e_ms=duration * 1000,
            visible_ms=1000 * (r.visible - r.start) if r.visible else None,
            ttft_ms=1000 * first if first is not None else None,
            tpot_ms=(duration - first) * 1000 / (out - 1)
            if first is not None and out and out > 1
            else None,
            itl_ms=[1000 * v for v in r.intervals],
            draft=r.mtp.get("num_draft_tokens"),
            accepted=r.mtp.get("num_accepted_draft_tokens"),
            turn=(len(wire["messages"]) + 1) // 2 if self.multi else None,
        )
        if probe:
            from .quality import grade

            row.update(probe=probe["id"], category=probe["category"], correct=grade(probe, r))
        return row, data


async def supervise(strategy, clock):
    """Stop admitting new work, then drain in-flight calls before cancelling the scheduler."""
    task = asyncio.create_task(strategy.run())
    try:
        while not task.done():
            clock.tick(time.perf_counter())
            if not clock.running and not clock.active:
                await asyncio.sleep(0)
                break
            await asyncio.wait([task], timeout=0.01)
        if task.done():
            await task
        if clock.running:
            clock.tick(time.perf_counter())
        if clock.running:
            clock.stop(time.perf_counter(), None if clock.trace else "请求预算耗尽")
        if clock.fatal:
            raise clock.fatal
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def execute(cfg, work, trace, clock, folder, probes, seed):
    mode, load = clock.mode, clock.load
    multi = work is not None and work.scene == "multi_turn"
    w = clock.minimum_warm
    op = mode != "closed"
    perf = cfg.performance
    n = perf.max_requests
    if op:
        n = (
            len(trace)
            if trace
            else min(n, math.ceil(load * (clock.max_span + perf.warmup.max_seconds) * 1.2) + 32)
        )
    pattern = None
    if clock.pattern:
        pattern = traffic.offsets(perf.open.traffic, load, clock.measure_span, perf.max_requests - w)
        n = len(pattern)
    if multi:
        n = math.ceil(n / perf.turns)
    args = Arguments(
        model=cfg.target.model,
        url=cfg.target.url,
        api_key=cfg.target.key(),
        api="modelbench",
        parallel=int(load) if not op else 1,
        open_loop=op,
        rate=load if op else -1,
        number=n,
        dataset="workload_trace" if op else ("custom_multi_turn" if multi else "line_by_line"),
        warmup_num=w,
        exclude_warmup_overlap=bool(not op and not multi and perf.warmup.exclude_overlap and w),
        outputs_dir=str(folder),
        no_test_connection=True,
        db_commit_interval=32,
        multi_turn=multi,
        total_timeout=math.ceil(cfg.target.timeout),
        device_count=cfg.target.device_count,
        seed=seed,
        log_every_n_query=1000000,
        stream=cfg.generation.stream,
    )
    args.number, args.parallel, args.rate = args.number[0], args.parallel[0], args.rate[0]
    plugin = MeasuredChat(args, cfg, clock, work, trace, probes)
    queue = MeasurementQueue()
    queue.transitions = args.exclude_warmup_overlap

    async def generate():
        if op:
            # Same arrival-offset contract as EvalScope's workload_trace, without persisting payloads.
            offsets = (
                [t[0] for t in trace]
                if trace
                else pattern or plan_offsets(load, perf.open.arrival, n, seed)
            )
            clock.offsets = offsets
            for i in range(w):
                yield {"index": i, "warm": True, BODY_META_ARRIVAL_OFFSET: i / load}, True
            for i, offset in enumerate(offsets):
                yield {"index": i + w, "offset": offset, BODY_META_ARRIVAL_OFFSET: offset}, False
        else:
            i = 0
            while i < n + w or args.exclude_warmup_overlap:
                yield {"index": i, "warm": i < w}, i < w
                i += 1

    async with AioHttpClient(args, plugin) as http:
        if multi:

            class Dialogues:
                def __len__(self):
                    return n + w

                def __getitem__(self, index):
                    return [Turn(messages=[dict(user(""), _index=index, _warm=index < w)])] + [
                        Turn(messages=[user(f"请根据第{step}轮的内容补充一条建议。")])
                        for step in range(1, perf.turns)
                    ]

            strategy = MultiTurnStrategy(args, plugin, http, queue, Dialogues())
        else:
            cls = OpenLoopStrategy if op else ClosedLoopStrategy
            strategy = cls(args, plugin, http, queue, generate())
        metrics, traces, timeline, db = await run_benchmark_pipeline(
            supervise(strategy, clock), queue, args, plugin
        )
    summary_result(args, metrics, db, traces, timeline)


def run_point(cfg, folder, scene, effort, cache, mode, load, budget, stage="scan", probes=None, seed=42):
    recovery_before = wait_idle(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    trace = load_trace(cfg) if mode == "replay" else None
    work = None if trace else Workload(cfg, scene, effort, cache, [scene, mode, load, stage, seed])
    perf = cfg.performance
    if load <= 0 or not math.isfinite(load):
        raise ValueError("负载必须是正数")
    if mode == "closed" and (not float(load).is_integer() or load > perf.closed.max_concurrency):
        raise ValueError("闭环并发非法")
    if mode == "open" and load > perf.open.max_rate:
        raise ValueError("开环速率超限")
    if scene == "multi_turn" and mode != "closed":
        raise ValueError("多轮对话只支持闭环")
    if trace and (len(trace) > perf.max_requests or trace[-1][0] > perf.max_point_seconds):
        raise ValueError("回放超过单档请求数或时长上限，请先分段")
    warm = 0
    if perf.warmup.enabled and not trace:
        warm = max(perf.warmup.min_requests, 2 * int(load) if mode == "closed" else 1)
    if warm * (perf.turns if scene == "multi_turn" else 1) >= perf.max_requests:
        raise ValueError("预热数量超过请求上限")
    with Monitor(cfg) as monitor:
        clock = Clock(cfg, mode, load, budget, monitor, warm, bool(trace))
        asyncio.run(execute(cfg, work, trace, clock, folder, probes or [], seed))
    dump(folder / "monitor.json", monitor.samples)
    dump(folder / "client.json", monitor.generator)
    dump(folder / "warmup.json", clock.windows)
    invalid = [clock.reason] if clock.reason else []
    if clock.exact and not trace and clock.rows:
        clock.end = max(clock.end, max(r["end"] for r in clock.rows))
    if (
        clock.start is not None
        and not trace
        and not clock.exact
        and clock.end - clock.start + 1e-6 < budget.duration
    ):
        invalid.append("测量窗口未完成")
    if not clock.start:
        invalid.append("未进入测量阶段")
    start = clock.start or clock.end
    scheduled = None
    if mode == "open" and clock.anchor is not None:
        scheduled = bisect_left(clock.offsets, clock.end - clock.anchor - 1e-7) - bisect_left(
            clock.offsets, start - clock.anchor - 1e-7
        )
        if clock.exact:
            scheduled = min(scheduled, clock.exact)
    result = analyze(
        cfg,
        mode,
        load,
        clock.rows,
        start,
        clock.end,
        monitor.samples,
        len(trace) if trace else budget.min_requests,
        invalid,
        work.names if work else None,
        stage,
        scheduled,
    )
    if clock.reason in ("连续两个窗口失败率超限", "在途请求达到保护上限", "接口连续失败或不可用"):
        result["halt"] = True
    result.update(
        scene=scene,
        effort=effort,
        cache=cache,
        stage=stage,
        seed=seed,
        recovery_before_s=recovery_before,
        client=monitor.summary(),
        folder=folder.name,
        input_calibration="replay" if trace else "tokenizer" if work.tk else "estimated",
        warmup_seconds=max(0, start - (clock.first or start)),
        steady_windows=len(clock.windows),
        phases={
            p: sum(r["phase"] == p for r in clock.rows)
            for p in ("warmup", "transition", "stabilize", "measure")
        },
    )
    with open(folder / "requests.jsonl", "w", encoding="utf-8") as out:
        for r in clock.rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    try:
        result["recovery_after_s"] = wait_idle(cfg)
    except RuntimeError as exc:
        result.update(passed=False, halt=True)
        result["reasons"].append(str(exc))
    dump(folder / "point.json", result)
    return result
