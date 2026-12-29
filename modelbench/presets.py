"""Named plans select scope and budget together. CLI overrides are applied last."""

import os

from .config import SHAPES, Functional, Performance
from .family import default_effort, infer

PRESETS = {
    "smoke": "连通、流式、计量、少量业务题、单并发",
    "quick": "精简功能与业务、短对话/普通/RAG、闭环与开环固定档",
    "standard": "混合流量固定档、关键功能与业务题",
    "full": "约 30 分钟综合测试，全部功能组、能力抽测、三场景开闭环固定档",
    "soak": "持续稳定性，默认 8 小时，仅单一固定负载",
    "prefill": "长输入短输出 1024/4096/8192/16384 × 1",
    "decode": "短输入长输出 128 × 256/512/1024/2048，定长",
}


FULL_SECONDS = 30 * 60
CHAT_SCENES = ("short_chat", "normal_chat", "rag")


def fixed_scan(data, args):
    """Use the same offered loads across services, independent of observed speed."""
    quick = args.preset == "quick"
    perf = data["performance"]
    closed, op = perf["closed"], perf["open"]
    levels = (1, 4) if quick else (1, 4, 8)
    rates = (0.5,) if quick else (0.25, 0.5)
    closed["levels"] = [c for c in levels if c <= closed.get("max_concurrency", 128)]
    op.update(
        rates=sorted({min(r, op.get("max_rate", 100)) for r in rates}),
        arrival="fixed",
        max_inflight=min(16, op.get("max_inflight", 256)),
    )
    duration = 30 if quick else 90
    perf.update(
        warmup=dict(enabled=True, adaptive=False, min_requests=2, exclude_overlap=True),
        max_point_seconds=duration + 15,
        exact_requests=None,
        soak=False,
    )
    data[args.profile] = dict(
        duration=duration, min_requests=4 if quick else 8, eval_limit=1 if quick else 6
    )
    if args.command in ("run", "perf") and args.max_time is None and args.preset == "full":
        args.max_time = FULL_SECONDS


def apply(data, args):
    preset = args.preset
    if not preset:
        args.profile = args.profile or "quick"
        return
    full = preset == "full"
    formal = args.command == "tune" and preset == "standard"
    profile = "full" if formal or full else "quick"
    if args.profile and args.profile != profile:
        raise ValueError("方案已指定预算，--profile 与 --preset 冲突")
    args.profile = profile
    if getattr(args, "suite", None):
        raise ValueError("不能同时指定 --suite 和 --preset")
    if preset in ("prefill", "decode", "soak") and args.command != "perf":
        raise ValueError("此方案使用 perf 子命令")
    t = data["target"]
    profile_name = t.get("model_profile") or infer(t["model"])
    g = data.setdefault("generation", {})
    g["reasoning_effort"] = (
        [default_effort(profile_name)] if profile_name else g.get("reasoning_effort", ["default"])[:1]
    )
    p = data.setdefault("performance", {})
    e = data.setdefault("evaluation", {})
    f = data.setdefault("functional", {})
    p.update(
        modes=["closed"],
        cache_profiles=["low_reuse"],
        workloads=["normal_chat"],
        scan_repetitions=1,
        data_mode="natural",
    )
    p["closed"] = {**p.get("closed", {}), "levels": [1]}
    p["open"] = {**p.get("open", {}), "rates": [min(1, p.get("open", {}).get("max_rate", 100))]}
    e["datasets"] = ["business"]
    maximum = t.get("max_model_len", 32768)

    def fits(name):
        shape = p.get("shapes", {}).get(name)
        i, o = (shape["input_tokens"], shape["output_tokens"]) if shape else SHAPES[name]
        return i + o <= maximum

    if preset in ("quick", "standard", "full"):
        p["modes"] = ["closed", "open"]
        f["suites"] = [
            "protocol",
            "streaming",
            "token_usage",
            "multi_turn",
            "tool_call",
            "structured_output",
        ]
        if preset == "standard":
            p["mix"] = {n: v for n, v in p.get("mix", Performance().mix).items() if fits(n)}
            p["workloads"] = ["mixed"]
            f["suites"].append("thinking")
        else:
            p["workloads"] = [s for s in CHAT_SCENES if fits(s)]
            if not p["workloads"] and not any(getattr(args, k, None) for k in ("input", "output", "scene")):
                raise ValueError("当前上下文不支持默认场景，请用 --input 和 --output 指定长度")
        if full:
            f["suites"] = Functional().suites
            if t.get("tokenizer_path") and maximum >= 1536:
                e["datasets"].append("needle_haystack")
            if os.getenv("MODELBENCH_VARIANT") != "lite":
                e["datasets"].append("general_mcq")
        if formal:
            p["closed"].update(levels=[], max_concurrency=min(32, p["closed"].get("max_concurrency", 128)))
            p["open"].update(rates=[], auto_rate=True)
            p["warmup"] = {
                **p.get("warmup", {}),
                "enabled": True,
                "adaptive": True,
                "exclude_overlap": True,
            }
            p.setdefault(
                "max_requests",
                max(
                    50000,
                    int(
                        p["open"].get("max_rate", 100)
                        * 1.3
                        * (data.get("full", {}).get("sustain", 1800) + p["warmup"].get("max_seconds", 180))
                    ),
                ),
            )
            data.setdefault("optimization", {})["max_refinements"] = 3
        else:
            fixed_scan(data, args)
    elif preset == "smoke":
        p["open"]["max_inflight"] = min(8, p["open"].get("max_inflight", 256))
        p["workloads"] = ["short_chat"]
        p["warmup"] = {"enabled": True, "adaptive": False, "min_requests": 2}
        f["suites"] = ["protocol", "streaming", "token_usage"]
        data["quick"] = dict(duration=10, min_requests=3, eval_limit=1)
    elif preset == "soak":
        p["soak"] = True
        duration = args.duration or 28800
        data["quick"] = dict(duration=duration, min_requests=1)
        if args.requests or args.mode == "both" or (args.concurrency and args.rate):
            raise ValueError("soak 仅允许一个持续负载")
        if args.max_requests is None and "max_requests" not in p:
            rate = float(args.rate[0]) if args.rate else 10
            if 0 < rate <= 10000:
                p["max_requests"] = max(50000, int((duration + 180) * rate * 1.5))
    else:
        if args.input or args.output or args.scene:
            raise ValueError("专项方案已定义长度，定制长度请直接用 --input 与 --output")
        args.input, args.output = (
            ([1024, 4096, 8192, 16384], [1]) if preset == "prefill" else ([128], [256, 512, 1024, 2048])
        )
        if preset == "decode" and args.fixed_output is None:
            args.fixed_output = True
