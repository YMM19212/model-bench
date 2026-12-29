"""Named plans select scope and budget together. CLI overrides are applied last."""

from .config import SHAPES, Functional, Performance
from .family import default_effort, infer

PRESETS = {
    "smoke": "连通、流式、计量、少量业务题、单并发",
    "quick": "精简功能与业务、短对话/普通/RAG、闭环与开环固定档",
    "standard": "独占混合负载寻优、关键功能与业务验收",
    "full": "独占全场景寻优、全部功能及配置数据集、不限制评测题量",
    "soak": "持续稳定性，默认 8 小时，仅单一固定负载",
    "prefill": "长输入短输出 1024/4096/8192/16384 × 1",
    "decode": "短输入长输出 128 × 256/512/1024/2048，定长",
}


def apply(data, args):
    preset = args.preset
    if not preset:
        args.profile = args.profile or "quick"
        return
    full = preset == "full"
    formal = preset in ("standard", "full")
    profile = "full" if formal else "quick"
    if args.profile and args.profile != profile:
        raise ValueError("方案已指定预算，--profile 与 --preset 冲突")
    args.profile = profile
    if getattr(args, "suite", None):
        raise ValueError("不能同时指定 --suite 和 --preset")
    if preset in ("prefill", "decode", "soak") and args.command != "perf":
        raise ValueError("此方案使用 perf 子命令")
    if args.command == "tune" and not formal:
        raise ValueError("自动寻优请使用 standard 或 full")
    t = data["target"]
    cap = set(t.get("capabilities", ["streaming", "usage", "parameters", "multi_turn"]))
    profile_name = t.get("model_profile") or infer(t["model"])
    g = data.setdefault("generation", {})
    if not full:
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
    if not full:
        e["datasets"] = ["business"]
    if formal:
        p["modes"] = ["closed", "open"]
        p["closed"]["levels"] = []
        p["open"].update(rates=[], auto_rate=True)
        p["warmup"] = {**p.get("warmup", {}), "enabled": True, "adaptive": True, "exclude_overlap": True}
        p["max_requests"] = p.get(
            "max_requests",
            max(
                50000,
                int(
                    (p["open"].get("max_rate", 100) * 1.3)
                    * (data.get("full", {}).get("sustain", 1800) + p["warmup"].get("max_seconds", 180))
                ),
            ),
        )
        maximum = t.get("max_model_len", 32768)

        def fits(name):
            shape = p.get("shapes", {}).get(name)
            i, o = (shape["input_tokens"], shape["output_tokens"]) if shape else SHAPES[name]
            if name == "multi_turn":
                i += (o + 80) * (p.get("turns", 3) - 1)
            return i + o <= maximum

        p["mix"] = {n: v for n, v in p.get("mix", Performance().mix).items() if fits(n)}
        p["workloads"] = ["mixed"]
        f["suites"] = [
            "protocol",
            "streaming",
            "token_usage",
            "multi_turn",
            "tool_call",
            "structured_output",
            "thinking",
        ]
        if full:
            p["workloads"] = [
                n for n in SHAPES if fits(n) and (n not in ("vision", "thinking", "multi_turn") or n in cap)
            ] + ["mixed"]
            p["cache_profiles"] = ["low_reuse", "shared_prefix"]
            f["suites"] = Functional().suites
            e["datasets"] = list(
                dict.fromkeys(["business", "needle_haystack", "general_mcq", *e.get("datasets", [])])
            )
            data.setdefault("full", {})["eval_limit"] = None
        else:
            p["closed"]["max_concurrency"] = min(32, p["closed"].get("max_concurrency", 128))
            data.setdefault("optimization", {})["max_refinements"] = 3
    elif preset == "smoke":
        p["open"]["max_inflight"] = min(8, p["open"].get("max_inflight", 256))
        p["workloads"] = ["short_chat"]
        p["warmup"] = {"enabled": True, "adaptive": False, "min_requests": 2}
        f["suites"] = ["protocol", "streaming", "token_usage"]
        data["quick"] = dict(duration=10, min_requests=3, eval_limit=1)
    elif preset == "quick":
        p["open"]["max_inflight"] = min(16, p["open"].get("max_inflight", 256))
        p.update(workloads=["short_chat", "normal_chat", "rag"], modes=["closed", "open"])
        p["closed"]["levels"] = [i for i in (1, 2, 4) if i <= p["closed"].get("max_concurrency", 128)]
        p["open"]["rates"] = [i for i in (0.5, 1, 2) if i <= p["open"].get("max_rate", 100)] or p["open"][
            "rates"
        ]
        p["warmup"] = {"enabled": True, "adaptive": False, "min_requests": 4}
        f["suites"] = [
            "protocol",
            "streaming",
            "token_usage",
            "multi_turn",
            "tool_call",
            "structured_output",
        ]
        data["quick"] = dict(duration=45, min_requests=10, eval_limit=5)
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
