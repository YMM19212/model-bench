"""Small, optional, read-only Prometheus sampler. No remote shell required."""

import math
import time
from threading import Event, Thread

import httpx
import psutil
from prometheus_client.parser import text_string_to_metric_families

GAUGES = {
    "num_requests_running": "running",
    "num_requests_waiting": "waiting",
    "kv_cache_usage_perc": "kv",
    "simple_kv_offload_used_blocks": "cpu_blocks",
    "simple_kv_offload_pending_store_blocks": "pending_blocks",
}
HARDWARE = {
    "DCGM_FI_DEV_GPU_UTIL": "gpu_util_pct",
    "DCGM_FI_DEV_FB_USED": "gpu_memory_mib",
    "DCGM_FI_DEV_POWER_USAGE": "gpu_power_w",
    "DCGM_FI_DEV_GPU_TEMP": "gpu_temp_c",
}
COUNTERS = {
    "num_preemptions_total": "preemptions",
    "prefix_cache_hits_total": "hits",
    "prefix_cache_queries_total": "queries",
    "spec_decode_num_accepted_tokens_total": "accepted",
    "spec_decode_num_draft_tokens_total": "draft",
    "spec_decode_num_verified_tokens_total": "verified",
    "simple_kv_offload_load_blocks_total": "restored_blocks",
    "kv_offload_load_bytes_total": "load_bytes",
    "kv_offload_store_bytes_total": "store_bytes",
}
for metric in ("queue", "prefill", "decode"):
    for suffix in ("sum", "count"):
        COUNTERS[f"request_{metric}_time_seconds_{suffix}"] = f"{metric}_{suffix}"


def parse_metrics(text, model):
    values = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if not sample.name.startswith("vllm:") or sample.labels.get("model_name", model) != model:
                continue
            key = sample.name.removeprefix("vllm:")
            name = GAUGES.get(key) or COUNTERS.get(key)
            if name and math.isfinite(sample.value):
                if name == "kv":
                    values[name] = max(values.get(name, 0), sample.value)
                else:
                    values[name] = values.get(name, 0) + sample.value
    return values


def scrape(http, cfg):
    if not cfg.target.metrics_url:
        return {}
    try:
        resp = http.get(cfg.target.metrics_url, timeout=3)
        resp.raise_for_status()
        return parse_metrics(resp.text, cfg.target.model)
    except (httpx.HTTPError, ValueError):
        return {}


def hardware(http, cfg):
    if not cfg.target.hardware_url:
        return {}
    try:
        resp = http.get(cfg.target.hardware_url, timeout=3)
        resp.raise_for_status()
        gauges = {}
        for family in text_string_to_metric_families(resp.text):
            for sample in family.samples:
                key = HARDWARE.get(sample.name)
                if key and math.isfinite(sample.value) and 0 <= sample.value < 1e9:
                    gauges[key] = max(gauges.get(key, 0), sample.value)
        return gauges
    except (httpx.HTTPError, ValueError):
        return {}


class Monitor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.done = Event()
        self.samples = []
        self.generator = []
        self.thread = Thread(target=self.collect, daemon=True)
        self.client = httpx.Client(trust_env=False)

    def collect(self):
        proc = psutil.Process()
        proc.cpu_percent()
        while not self.done.is_set():
            try:
                self.generator.append(
                    dict(
                        t=time.perf_counter(),
                        cpu_pct=proc.cpu_percent(),
                        rss_mb=proc.memory_info().rss / 1048576,
                    )
                )
            except (psutil.Error, OSError):
                pass
            values = {**scrape(self.client, self.cfg), **hardware(self.client, self.cfg)}
            if values:
                self.samples.append(dict(t=time.perf_counter(), **values))
            self.done.wait(self.cfg.performance.sample_interval)

    def summary(self):
        return dict(
            samples=len(self.generator),
            **{
                k + "_max": max((s[k] for s in self.generator[1 if k == "cpu_pct" else 0 :]), default=None)
                for k in ("cpu_pct", "rss_mb")
            },
        )

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.done.set()
        if self.thread.ident:
            self.thread.join()
            values = {**scrape(self.client, self.cfg), **hardware(self.client, self.cfg)}
            if values:
                self.samples.append(dict(t=time.perf_counter(), **values))
        self.client.close()


def summarize(samples, start, end):
    selected = [s for s in samples if start <= s["t"] <= end]
    result = {"samples": len(selected)}
    for g in [*GAUGES.values(), *HARDWARE.values()]:
        vals = [s[g] for s in selected if g in s]
        if vals:
            result[g + "_max"] = max(vals)
    for k in COUNTERS.values():
        vals = [s[k] for s in selected if k in s]
        if len(vals) >= 2 and all(b >= a for a, b in zip(vals, vals[1:])):
            result[k] = vals[-1] - vals[0]
    for key, numer, denom in [("prefix_hit", "hits", "queries"), ("mtp_acceptance", "accepted", "draft")]:
        if result.get(denom) and numer in result:
            result[key] = result[numer] / result[denom]
    for key in ["queue", "decode", "prefill"]:
        if result.get(key + "_count") and key + "_sum" in result:
            result[key + "_ms"] = 1000 * result[key + "_sum"] / result[key + "_count"]
    return result


def wait_idle(cfg):
    if not cfg.target.metrics_url or not cfg.target.exclusive:
        return
    start = time.perf_counter()
    deadline = start + cfg.performance.recovery_timeout
    with httpx.Client(trust_env=False) as http:
        while True:
            vals = scrape(http, cfg)
            if not {"running", "waiting"} <= vals.keys():
                raise RuntimeError("独占测试无法确认队列状态，请检查 metrics_url 或取消该配置")
            if not vals["running"] and not vals["waiting"]:
                return time.perf_counter() - start
            if time.perf_counter() >= deadline:
                raise RuntimeError("等待队列未清空，已停止后续发压")
            time.sleep(0.5)
