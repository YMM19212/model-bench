"""Deterministic task scorers and paired quality checks. Never execute a model-proposed tool."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from statistics import mean

from .confidence import upper95
from .protocol import client, request
from .util import dump, fingerprint, jsonl, read
from .verify import TOOL
from .workloads import picture, settings, user


def grade(case, reply):
    if reply.error or reply.finish == "length":
        return False
    expected = case["expected"]
    try:
        if case.get("tool"):
            if len(reply.calls) != 1 or reply.finish != "tool_calls":
                return False
            func = next(iter(reply.calls.values()))["function"]
            return func["name"] == case["tool"] and json.loads(func["arguments"]) == expected
        if isinstance(expected, (dict, list)):
            return json.loads(reply.text) == expected
        return reply.text.strip() == str(expected)
    except (ValueError, TypeError, KeyError):
        return False


def probes(cfg, n, effort, scene, stride=4):
    if cfg.optimization.business_probes:
        if not cfg.evaluation.business_file:
            raise ValueError("带压业务复验需要 --dataset 或 evaluation.business_file")
        groups = defaultdict(list)
        for i, case in enumerate(jsonl(cfg.evaluation.business_file)):
            cat = case["category"]
            if len(groups[cat]) < n:
                body = {
                    **settings(cfg, effort),
                    "max_tokens": cfg.evaluation.max_tokens,
                    "messages": [user(case["prompt"])],
                }
                groups[cat].append(
                    dict(
                        id=f"business-{i}",
                        category=cat,
                        body=body,
                        stride=stride,
                        expected=case["expected"],
                    )
                )
        if not groups or any(len(v) < n for v in groups.values()):
            raise ValueError(f"配对业务题每类需要至少 {n} 道")
        return [case for batch in zip(*groups.values()) for case in batch]
    categories = ["计算", "抽取"]
    if "tool_call" in cfg.target.capabilities:
        categories.append("工具")
    if scene == "vision":
        categories = ["视觉"]
    cases = []
    for i in range(n):
        for kind in categories:
            a, b = 107 + i, 39 + i % 37
            body = {
                **settings(cfg, effort),
                "max_tokens": min(cfg.evaluation.max_tokens, 512 if effort in ("off", "default") else 2048),
            }
            task = {"id": f"{kind}-{i}", "category": kind, "stride": stride, "body": body}
            if kind == "计算":
                task["expected"] = str(a + b)
                body["messages"] = [user(f"请计算 {a}+{b}，只输出整数，不要解释。")]
            elif kind == "抽取":
                task["expected"] = {"id": a, "count": b}
                body["messages"] = [
                    user(f"单据编号 {a}，数量 {b}。只输出 JSON 对象，两个整数键为 id 和 count。")
                ]
                if "structured_output" in cfg.target.capabilities:
                    body["response_format"] = {"type": "json_object"}
            elif kind == "工具":
                city = ["上海", "北京", "杭州", "苏州", "西安", "长沙", "成都", "天津"][i % 8]
                days = i % 7 + 1
                task.update(expected={"city": city, "days": days}, tool="weather")
                body.update(
                    messages=[user(f"工单 {i + 1}，请调用天气工具查询{city}未来{days}天的天气。")],
                    tools=[TOOL],
                    tool_choice="required",
                )
            else:
                number = str(1000 + i)
                task["expected"] = number
                body["messages"] = [
                    user([picture(number), {"type": "text", "text": "只返回图片中的数字。"}])
                ]
            cases.append(task)
    return cases


def baseline(cfg, folder, cases):
    path = folder / ("baseline-" + fingerprint(cases)[:12] + ".json")
    scores = read(path) if path.exists() else {}
    with client(cfg) as http:
        for case in cases:
            if case["id"] not in scores:
                r = request(http, cfg, case["body"])
                scores[case["id"]] = {"ok": grade(case, r), "error": r.error, "finish": r.finish}
                dump(path, scores)
    return scores


def paired(cases, base, loaded, limit, required, floor=0.8, formal=True):
    by = defaultdict(list)
    loaded = {r["probe"]: r for r in loaded if r.get("probe") and r.get("phase") == "measure"}
    for case in cases:
        key = case["id"]
        by[case["category"]].append((base.get(key), loaded.get(key)))
    result = {}
    for cat, all_pairs in by.items():
        pairs = [(x, y) for x, y in all_pairs if x and y]
        if not pairs:
            result[cat] = {"n": 0, "status": "insufficient"}
            continue
        deltas = [int(a["ok"]) - int(b["correct"]) for a, b in pairs]
        rng = random.Random(42)
        samples = sorted(100 * mean(rng.choices(deltas, k=len(pairs))) for _ in range(1500))
        lo, hi = samples[37], samples[-38]
        low = mean(int(a["ok"]) for a, b in pairs)
        high = mean(int(b["correct"]) for a, b in pairs)
        status = "pass" if hi <= limit else "fail" if lo > limit else "uncertain"
        losses = deltas.count(1)
        upper = 100 * upper95(losses, len(pairs))
        if formal and status == "pass" and upper > limit:
            status = "uncertain"
        if min(low, high) < floor:
            status = "fail"
        if len(pairs) < max(required, len(all_pairs)) or not low or any(a["error"] for a, b in pairs):
            status = "insufficient"
        result[cat] = dict(
            n=len(pairs),
            baseline=low,
            loaded=high,
            drop_pp=100 * mean(deltas),
            ci95=[lo, hi],
            losses=losses,
            loss_upper95_pp=upper,
            floor=floor,
            formal=formal,
            status=status,
            truncated=sum(b["finish"] == "length" for _, b in pairs),
            empty=sum(b["error"] in ("empty", "reasoning_only") for _, b in pairs),
        )
    return result
