import json
import sqlite3

import pytest
import yaml

from modelbench.cli import main
from modelbench.engine import run_point
from modelbench.util import jsonl, read, snapshot


def run(cfg, folder, mode="closed", load=2, scene="short_chat"):
    return run_point(cfg, folder, scene, "default", "low_reuse", mode, load, cfg.quick)


def db_count(folder):
    with sqlite3.connect(folder / "benchmark_data.db") as db:
        return db.execute("select count(*) from result").fetchone()[0]


def test_closed_evalscope_and_credentials(cfg, server, tmp_path, monkeypatch):
    cfg.target.api_key_env = "BENCH_SECRET"
    key = "private-test-value-for-api"
    monkeypatch.setenv("BENCH_SECRET", key)
    r = run(cfg, tmp_path)
    assert r["passed"] and r["phases"]["warmup"] == 4 and r["peak_inflight"] == 2
    assert r["requests"] == db_count(tmp_path)
    assert r["stats"]["ttft_ms"]["p50"] <= r["stats"]["visible_ms"]["p50"]
    assert read(tmp_path / "benchmark_summary.json")
    assert all(v == "Bearer " + key for v in server.auth)
    for f in tmp_path.iterdir():
        if f.is_file():
            assert key.encode() not in f.read_bytes()


def test_open_fixed_arrival_is_independent_and_drains(cfg, server, tmp_path):
    server.delay = 0.097
    cfg.performance.warmup.enabled = False
    cfg.quick.duration = 0.32
    r = run(cfg, tmp_path, "open", 20)
    assert r["requests"] == 7 == db_count(tmp_path) and server.peak >= 2
    assert r["drain_s"] > 0 and server.active == 0
    assert r["stats"]["lag_ms"]["p95"] < 80
    assert read(tmp_path / "benchmark_args.json")["parallel"] == -1


def test_adaptive_excludes_pre_measurement_from_sqlite(cfg, server, tmp_path):
    w = cfg.performance.warmup
    w.adaptive = True
    w.window = 0.08
    w.min_completed = 2
    w.ttft_cv = w.throughput_cv = 0.7
    r = run(cfg, tmp_path)
    assert r["steady_windows"] >= 3 and r["phases"]["stabilize"] > 0
    assert r["requests"] == db_count(tmp_path)
    assert len(server.bodies) > r["requests"]


def test_limit_stops_new_open_arrivals_and_drains(cfg, server, tmp_path):
    server.delay = 0.15
    cfg.performance.warmup.enabled = False
    cfg.performance.open.max_inflight = 2
    r = run(cfg, tmp_path, "open", 60)
    assert len(server.bodies) == 2 and r["halt"] and not r["valid"]
    assert r["drain_s"] > 0 and server.active == 0


def test_broken_stream_stops_without_hanging(cfg, server, tmp_path):
    server.omit_done = True
    cfg.performance.warmup.enabled = False
    r = run(cfg, tmp_path, load=1)
    assert r["halt"] and r["errors"] == {"broken_stream": 3}
    assert db_count(tmp_path) == 3


def test_timeout_and_no_measurement(cfg, server, tmp_path):
    server.delay = 1.35
    cfg.target.timeout = 1
    cfg.performance.warmup.max_seconds = 0.15
    r = run(cfg, tmp_path, load=1)
    assert not r["valid"] and r["requests"] == db_count(tmp_path) == 0
    assert next(jsonl(tmp_path / "requests.jsonl"))["error"] == "timeout"


def test_multi_turn_uses_real_history(cfg, server, tmp_path):
    cfg.performance.warmup.enabled = False
    r = run(cfg, tmp_path, load=1, scene="multi_turn")
    assert r["passed"] and server.bodies[1]["messages"][1] == {"role": "assistant", "content": "3"}
    assert r["requests"] == db_count(tmp_path)
    assert [row["turn"] for row in jsonl(tmp_path / "requests.jsonl")][:3] == [1, 2, 3]


def test_one_token_and_no_stream(cfg, server, tmp_path):
    server.output_tokens = 1
    cfg.generation.stream = False
    r = run(cfg, tmp_path)
    assert r["passed"] and r["stats"]["tpot_ms"]["p95"] is None and r["stats"]["ttft_ms"]["n"] == 0


def test_timed_replay(cfg, server, tmp_path):
    cfg.performance.trace = tmp_path / "trace.jsonl"
    cfg.performance.trace.write_text(
        "".join(
            json.dumps({"timestamp": n, "body": {"messages": [{"role": "user", "content": "hi"}]}}) + "\n"
            for n in [1.1, 1, 1.2]
        )
    )
    r = run(cfg, tmp_path / "results", "replay", 1, "replay")
    assert r["requests"] == 3 and r["phases"]["warmup"] == 0 and r["passed"]
    rows = list(jsonl(tmp_path / "results" / "requests.jsonl"))
    assert rows[-1]["planned"] - rows[0]["planned"] == pytest.approx(0.2)


def test_cli_resume_offline_export_and_comparison(cfg, server, tmp_path, monkeypatch):
    def invoke(*args):
        monkeypatch.setattr("sys.argv", ["modelbench", *map(str, args)])
        return main()

    config = tmp_path / "mini.yaml"
    cfg.performance.closed.levels = [1]
    config.write_text(yaml.safe_dump(snapshot(cfg)))
    args = ["perf", "-c", config, "--mode", "closed", "--output", tmp_path / "runs"]
    assert invoke(*args, "--dry-run") == 0 and not server.bodies
    assert invoke(*args) == 0
    root = next((tmp_path / "runs").iterdir())
    before = len(server.bodies)
    assert invoke(*args, "--resume", root) == 0 and len(server.bodies) == before + 1
    assert invoke("report", root) == 0 and invoke("compare", root, root) == 0
    assert (root / "report.html").stat().st_size > 10000 and (root / "comparison.html").is_file()
    assert read(root / "summary.json")["studies"][0]["capacity"] == 1
    assert "short_chat" in (root / "request_metrics.csv").read_text()
    assert "ttft_ms_p95" in (root / "point_metrics.csv").read_text()
    cfg.generation.seed += 1
    config.write_text(yaml.safe_dump(snapshot(cfg)))
    assert invoke(*args, "--resume", root) == 2


def test_fractional_timeout(cfg, server, tmp_path):
    cfg.target.timeout = 0.025
    server.delay = 0.12
    cfg.performance.warmup.enabled = False
    r = run(cfg, tmp_path, load=1)
    assert r["halt"] and r["errors"] == {"timeout": 3}
    assert r["success"] == 0


def test_sweep_and_verification_using_real_pipeline(cfg, server, tmp_path):
    from modelbench.tune import run_matrix

    cfg.performance.warmup.enabled = False
    cfg.performance.closed.levels = [1, 2]
    cfg.optimization.repetitions = 2
    results = run_matrix(cfg, tmp_path, "quick", "closed", None, None, True)
    result = results[0]
    assert result["candidate"] == 2 and result["recommended"] == 2
    assert result["status"] == "仅性能通过，质量未验证"
    assert all(r["rounds"] == 2 for r in result["table"])
    assert result["checks"] == [{"load": 2, "sustained": True, "quality": {}}]
