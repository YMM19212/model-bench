from modelbench.analysis import analyze, distribution, select, stable
from modelbench.monitor import parse_metrics, summarize
from modelbench.quality import paired
from modelbench.tune import Study, closed_levels, open_levels, refine


def point(load, g, tps, ms, ok=True, valid=True, stage="scan"):
    return dict(
        load=load,
        goodput=g,
        output_tps=tps,
        completed_rps=g,
        stage=stage,
        stats={"ttft_ms": {"p95": ms}},
        valid=valid,
        passed=ok and valid,
    )


def row(t=1, **overrides):
    r = dict(
        scenario="short_chat",
        phase="measure",
        start=t,
        end=t + 0.2,
        e2e_ms=200,
        ttft_ms=60,
        visible_ms=80,
        tpot_ms=20,
        stream=True,
        error=None,
        finish="stop",
        input_tokens=400,
        output_tokens=8,
        cached=200,
        itl_ms=[5, 12],
        inflight=1,
    )
    return {**r, **overrides}


def test_select_capacity_knee_and_lowest_qualifying_load():
    pts = [
        point(8, 50, 80, 40),
        point(16, 87, 135, 80),
        point(24, 95, 160, 100),
        point(32, 100, 167, 119),
        point(48, 85, 173, 143, False),
        point(64, 230, 260, 150, False, False),
    ]
    decision = select(pts)
    assert decision["peak"]["load"] == 48
    assert decision["capacity"] == 32 and not decision["bound_only"]
    assert decision["knee"] == 24 and decision["candidate"] == 24
    assert decision["recommended"] is None
    assert refine(pts, "closed", 0.95) == 40
    assert select(pts[:4])["bound_only"]
    assert select(pts[4:])["candidate"] is None
    assert select(pts, required=2)["candidate"] is None
    assert select(pts + [point(24, 82, 160, 100, False, stage="repeat")])["candidate"] == 32
    assert select(pts + [point(256, 210, 310, 25, stage="quality")])["capacity"] == 32


def test_sweep_limits(cfg):
    cfg.performance.closed.levels = []
    assert closed_levels(cfg) == [1, 2, 4]
    cfg.performance.open.rates = []
    assert open_levels(cfg, 10) == [2, 4, 6, 8, 9, 10, 11, 12.5]
    assert open_levels(cfg, None) == []
    assert max(open_levels(cfg, 300)) == 100


def test_cohort_excludes_warmup_and_drain(cfg):
    rows = [
        row(0.1, phase="warmup"),
        row(0.4, phase="stabilize"),
        row(0.6, phase="transition"),
        row(),
        row(1.95),
    ]
    r = analyze(cfg, "closed", 1, rows, 0, 2, [], 2)
    assert r["passed"] and r["requests"] == 2 and r["goodput"] == 1
    assert r["output_tps"] == 4 and r["completed_rps"] == 0.5
    assert r["drain_s"] > 0.1 and r["cache_hit"] == 0.5
    assert not analyze(cfg, "closed", 1, rows, 0, 2, [], 3)["valid"]
    assert not analyze(cfg, "closed", 1, rows, 0, 2, [], 2, expected=["rag"])["valid"]


def test_slo_per_scenario_and_optional_metrics(cfg):
    rows = [row(t=0.001 * i) for i in range(100)] + [row(scenario="rag", ttft_ms=4001)]
    r = analyze(cfg, "closed", 2, rows, 0, 2, [], 10)
    assert r["valid"] and not r["passed"] and r["goodput"] == 50
    assert "rag P95 ttft_ms" in r["reasons"]
    rows = [row(output_tokens=1, tpot_ms=None), row(stream=False, ttft_ms=None, tpot_ms=None)]
    assert analyze(cfg, "closed", 1, rows, 0, 2, [], 1)["passed"]
    rows.append(row(tpot_ms=None))
    assert not analyze(cfg, "closed", 1, rows, 0, 2, [], 1)["passed"]
    assert distribution(range(1, 101))["p95"] == 95


def test_backlog_and_client_overload(cfg):
    r = analyze(cfg, "open", 10, [row(i / 10, end=4, lag_ms=150) for i in range(20)], 0, 2, [], 1)
    assert not r["valid"] and "发压调度滞后" in r["reasons"] and "队列持续增长" in r["reasons"]
    r = analyze(cfg, "open", 10, [row()], 0, 2, [], 1)
    assert not r["valid"] and "实际发压速率偏离目标" in r["reasons"]


def test_steady_state_and_drift(cfg):
    w = cfg.performance.warmup
    windows = [dict(n=15, rps=12, latency=75, active=2, waiting=0) for _ in range(3)]
    assert stable(windows, w) and not stable(windows[:2], w)
    windows[2]["rps"] = 3
    assert not stable(windows, w)
    rows = [row(j + i / 100, ttft_ms=100 + j * 50) for j, n in enumerate([20, 15, 12]) for i in range(n)]
    r = analyze(cfg, "closed", 2, rows, 0, 3, [], 40, stage="sustain")
    assert not r["passed"] and len(r["segments"]) == 3


def test_metric_deltas_account_for_counter_resets():
    values = parse_metrics(
        'vllm:num_requests_waiting{model_name="other"} 3\nvllm:kv_cache_usage_perc 0.3\n', "demo"
    )
    assert values == {"kv": 0.3}
    samples = [
        dict(t=0, hits=30, queries=500, accepted=1, draft=3, preemptions=9),
        dict(t=1, hits=40, queries=520, accepted=4, draft=7, preemptions=1),
    ]
    r = summarize(samples, 0, 1)
    assert r["prefix_hit"] == 0.5 and r["mtp_acceptance"] == 0.75 and "preemptions" not in r


def test_paired_quality_classes():
    cases = [dict(id=i, category="计算") for i in range(100)]
    base = {i: dict(ok=True, error=None) for i in range(100)}
    rows = [dict(probe=i, phase="measure", finish="stop", correct=True, error=None) for i in range(100)]

    def score(data):
        return paired(cases, base, data, 2, 100)["计算"]["status"]

    # IDs are nonempty strings in real runs.
    for r, c in zip(rows, cases):
        c["id"] = r["probe"] = str(c["id"])
    base = {str(k): v for k, v in base.items()}
    assert score(rows) == "uncertain" and score(rows[:-1]) == "insufficient"
    rows[0]["correct"] = False
    assert score(rows) == "uncertain"
    for r in rows[:20]:
        r["correct"] = False
    assert score(rows) == "fail"


def test_full_requires_actual_confirmation(cfg, tmp_path, monkeypatch):
    cfg.full.sustain = 5
    study = Study(cfg, tmp_path, "full", "short_chat", "off", "low_reuse", "closed")
    monkeypatch.setattr(study, "point", lambda *a, **k: dict(passed=True))
    d = select([point(1, 10, 30, 10)])
    study.confirm(d)
    assert d["recommended"] is None and d["checks"][0]["sustained"]
