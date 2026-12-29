"""EvalScope benchmark integration and offline, deterministic Chinese examples."""

import json
import re
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from .protocol import client, request
from .quality import grade
from .util import dump, jsonl, read
from .workloads import DOCUMENT, fit_text, get_tokenizer, settings, user

ASSETS = Path(__file__).parent / "assets"


def business(cfg, effort, limit):
    groups = defaultdict(list)
    cases = list(jsonl(cfg.evaluation.business_file or ASSETS / "business.jsonl"))
    fields = defaultdict(lambda: [0, 0, 0])
    with client(cfg) as http:
        for i, case in enumerate(cases):
            key = case["category"]
            if limit and len(groups[key]) >= limit:
                continue
            body = {
                **settings(cfg, effort),
                "messages": [user(case["prompt"])],
                "max_tokens": cfg.evaluation.max_tokens,
            }
            r = request(http, cfg, body)
            groups[key].append(
                dict(i=i, id=case.get("id", i), ok=grade(case, r), error=r.error, finish=r.finish)
            )
            if isinstance(case["expected"], dict):
                groups[key][-1]["fenced"] = r.text.strip().startswith("```")
                try:
                    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", r.text.strip(), flags=re.I)
                    pred = json.loads(text)
                except ValueError:
                    pred = {}
                if not isinstance(pred, dict) or r.error:
                    pred = {}
                counts = fields[key]
                counts[0] += sum(k in pred and pred[k] == v for k, v in case["expected"].items())
                counts[1] += len(pred)
                counts[2] += len(case["expected"])
    results = []
    for k, rows in groups.items():
        obj = dict(
            name=k,
            n=len(rows),
            score=mean(int(r["ok"]) for r in rows),
            metric="exact_match",
            cases=rows,
            status="ERROR" if any(r["error"] for r in rows) else "OK",
        )
        if k in fields:
            tp, pred, total = fields[k]
            obj.update(
                field_accuracy=tp / max(1, total),
                f1=2 * tp / max(1, pred + total),
                fenced=sum(bool(r.get("fenced")) for r in rows),
            )
        results.append(obj)
    if not results:
        raise ValueError("没有业务题")
    return results


def needle(cfg, effort, quick, long_context=False):
    tk = get_tokenizer(cfg)
    if not tk:
        return [{"name": "中文长文检索", "status": "SKIP", "note": "需要本地分词器"}]
    cells = []
    base = settings(cfg, effort)
    sizes = [1024, 8192] if quick else [1024, 8192, 32768]
    if long_context:
        sizes = [131072, 262144, cfg.target.max_model_len - 576]
    with client(cfg) as http:
        for n in sorted(set(sizes)):
            if n < 128 or n + 512 > cfg.target.max_model_len:
                continue
            for depth in [10, 90] if quick else [5, 25, 50, 75, 95]:
                answer = str(110000 + ((n * 31 + depth * 103) % 880000))
                prefix = "下面是多段记录。\n"
                suffix = "\n核查标记对应的六位数值是多少？只回答数字。"
                mark = f"\n核查标记为 {answer}。\n"
                text = fit_text(tk, base, n, prefix, suffix, DOCUMENT)
                pos = int(len(text) * depth / 100)
                text = fit_text(tk, base, n, text[:pos] + mark, suffix, DOCUMENT)
                body = {**base, "messages": [user(text)], "max_tokens": 512}
                r = request(http, cfg, body)
                cells.append(
                    dict(
                        tokens=n,
                        depth=depth,
                        actual=r.usage.get("prompt_tokens"),
                        correct=grade({"expected": answer}, r),
                        error=r.error,
                    )
                )
    return [
        dict(
            name="中文长文检索",
            n=len(cells),
            score=sum(c["correct"] for c in cells) / len(cells) if cells else None,
            metric="exact_match",
            cells=cells,
            status="OK" if cells and not any(c["error"] for c in cells) else "ERROR",
        )
    ]


@contextmanager
def dataset_view(opts):
    """EvalScope 1.16 may remove dataset_infos.json from explicit local mirrors.

    Give the loader a temporary view without that file, keeping user data untouched.
    """
    path = opts.get("dataset_id")
    if not path or not (Path(path) / "dataset_infos.json").is_file():
        yield opts
        return
    with TemporaryDirectory(prefix="modelbench-data-") as name:
        for item in Path(path).iterdir():
            if item.name != "dataset_infos.json":
                (Path(name) / item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
        yield {**opts, "dataset_id": name}


def native(cfg, name, effort, limit, folder):
    opts = dict(cfg.evaluation.dataset_args.get(name, {}))
    if name == "general_mcq" and not ("dataset_id" in opts or "local_path" in opts):
        opts.update(dataset_id=str(ASSETS / "mcq"), subset_list=["service"])
    if cfg.evaluation.offline:
        path = opts.get("dataset_id") or opts.get("local_path")
        if not path or not Path(path).exists():
            return [
                {
                    "name": name,
                    "status": "SKIP",
                    "note": "离线数据未配置，请设置 dataset_args." + name + ".dataset_id",
                }
            ]
    if name in ("ocr_bench", "mmmu_pro") and "vision" not in cfg.target.capabilities:
        return [{"name": name, "status": "SKIP", "note": "未声明视觉能力"}]
    from evalscope import TaskConfig, run_task

    body = settings(cfg, effort, False)
    extras = {k: body.pop(k) for k in ("chat_template_kwargs", "top_k") if k in body}
    for key in ("model", "stream_options"):
        body.pop(key, None)
    generation = dict(
        **body,
        extra_body=extras,
        max_tokens=cfg.evaluation.max_tokens,
        timeout=cfg.target.timeout,
        retries=0,
    )
    with dataset_view(opts) as options:
        task = TaskConfig(
            model=cfg.target.model,
            api_url=cfg.target.base_url,
            api_key=cfg.target.key() or "EMPTY",
            eval_type="openai_api",
            datasets=[name],
            dataset_args={name: options},
            generation_config=generation,
            eval_batch_size=cfg.evaluation.concurrency,
            seed=cfg.generation.seed,
            limit=limit,
            work_dir=str(folder.resolve()),
            no_timestamp=True,
        )
        rep = run_task(task)[name]
    execution = rep.execution_summary
    return [
        dict(
            name=name,
            n=rep.num,
            score=rep.score,
            metric=rep.primary_metric.name if rep.primary_metric else None,
            metrics={m.name: {"score": m.score, "n": m.num} for m in rep.metrics},
            status="ERROR"
            if not rep.num or execution and (execution.incomplete or execution.errored)
            else "OK",
        )
    ]


def evaluate(cfg, root, profile, long_context=False):
    results = []
    budget = getattr(cfg, profile)
    for effort in cfg.generation.reasoning_effort:
        for name in ["needle_haystack"] if long_context else cfg.evaluation.datasets:
            if not name.replace("_", "").isalnum():
                raise ValueError("无效评测集名称")
            folder = root / effort / name
            path = folder / "scores.json"
            if path.exists() and all(r["status"] == "OK" for r in read(path)):
                results.extend(read(path))
                continue
            try:
                if name == "business":
                    scores = business(cfg, effort, budget.eval_limit)
                elif name == "needle_haystack":
                    scores = needle(cfg, effort, profile == "quick", long_context)
                else:
                    scores = native(cfg, name, effort, budget.eval_limit, folder)
            except Exception as exc:
                scores = [dict(name=name, status="ERROR", note=type(exc).__name__)]
                print(f"评测 {name} 失败，{type(exc).__name__}，请查看对应任务日志")
            for item in scores:
                threshold = cfg.evaluation.thresholds.get(name)
                item.update(
                    effort=effort,
                    dataset=name,
                    threshold=threshold,
                    accepted=None
                    if threshold is None
                    else item["status"] == "OK"
                    and item.get("score") is not None
                    and item["score"] >= threshold,
                )
            dump(path, scores)
            results.extend(scores)
    dump(root / "scores.json", results)
    return results
