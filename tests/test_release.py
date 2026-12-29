import json
from pathlib import Path

import pytest
import yaml

from modelbench.analysis import analyze
from modelbench.cli import input_state, main
from modelbench.confidence import upper95
from modelbench.config import Config
from modelbench.engine import run_point
from modelbench.family import infer
from modelbench.options import parse_args, resolve
from modelbench.quality import paired
from modelbench.tune import plateau
from modelbench.util import read, snapshot
from modelbench.workloads import plan_offsets, settings


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for k in ["MODELBENCH_VARIANT", "MODELBENCH_CONFIG", "MODELBENCH_TOKENIZER_ROOT"]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path))
    monkeypatch.setenv("MODELBENCH_OUTPUT_DIR", str(tmp_path / "results"))


def call(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["model-bench", *map(str, args)])
    return main()


def config(cfg, tmp_path):
    f = tmp_path / "model.yaml"
    f.write_text(yaml.safe_dump(snapshot(cfg)))
    return f


@pytest.mark.parametrize(
    "model,profile",
    [
        ("Qwen/Qwen2.5-72B-Instruct", "qwen2"),
        ("Qwen3-8B", "qwen3"),
        ("Qwen3.5-35B-A3B", "qwen3"),
        ("Qwen3.6-27B", "qwen3"),
        ("Qwen3-235B-A22B-Instruct-2507", "qwen3-instruct"),
        ("Qwen3-VL-32B-Thinking", "qwen3-thinking"),
        ("Qwen4-35B-A3B", "qwen4"),
        ("Qwen3-Embedding-8B", None),
        ("non-qwen", None),
    ],
)
def test_family(model, profile):
    assert infer(model) == profile


def test_contracts(monkeypatch):
    monkeypatch.setenv("MODELBENCH_CONFIG", str(Path("packaging/default.yaml").resolve()))
    for name in ("Qwen2.5-7B-Instruct", "Qwen3-8B", "Qwen3-4B-Instruct-2507"):
        cfg = resolve(parse_args(["perf", "--model", name, "--dry-run"]))
        assert (
            not cfg.target.trust_local_tokenizer
            and not cfg.target.tokenizer_path
            and not cfg.target.exclusive
        )
        body = settings(cfg, cfg.generation.reasoning_effort[0])
        assert "top_k" not in body and "reasoning_effort" not in body
        if name == "Qwen3-8B":
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
            assert settings(cfg, "on")["chat_template_kwargs"]["enable_thinking"]
        else:
            assert "chat_template_kwargs" not in body
        with pytest.raises(ValueError):
            resolve(parse_args(["perf", "--model", name, "--thinking", "xhigh", "--dry-run"]))


def test_manage(monkeypatch, tmp_path):
    args = ["target", "add", "lab", "--url", "http://localhost/v1", "--model"]
    assert call(monkeypatch, *args, "other") == 2
    assert call(monkeypatch, *args, "Qwen3-8B") == 0
    assert call(monkeypatch, *args, "Qwen3-8B") == 2
    for action in ("inspect", "use"):
        assert call(monkeypatch, "target", action, "lab") == 0
    assert call(monkeypatch, "target", "list") == 0
    assert resolve(parse_args(["check"])).target.model_profile == "qwen3"
    assert call(monkeypatch, "target", "use", "../x") == 2
    assert call(monkeypatch, "target", "reset") == 0
    assert call(monkeypatch, "check") == 2


def test_budget_modes():
    cfg = resolve(parse_args("run --profile full --exclusive --dry-run".split()))
    assert cfg.full.model_dump() == dict(duration=180, min_requests=200, sustain=1800, eval_limit=None)
    cfg = Config.model_validate(dict(target=cfg.target, full={"min_requests": 700}))
    assert cfg.full.duration == 180 and cfg.full.min_requests == 700 and cfg.full.eval_limit is None
    cfg = resolve(parse_args("--mode open --max-rate 0.5 --dry-run".split()))
    assert cfg.performance.open.rates == [0.5]
    for line in [
        "--concurrency 1 --arrival poisson",
        "--requests 10 --duration 30s",
        "--prefix-ratio .5 --cache-mode low_reuse",
        "tune --requests 10",
        "--suite replay --mode both",
    ]:
        with pytest.raises(ValueError):
            resolve(parse_args((line + " --dry-run").split()))


@pytest.mark.parametrize(
    "preset,studies",
    [("smoke", 1), ("quick", 6), ("standard", 2), ("full", 6), ("soak", 1), ("prefill", 4)],
)
def test_preview(preset, studies, monkeypatch, capsys):
    cmd = "run" if preset not in ("soak", "prefill") else "perf"
    assert call(monkeypatch, cmd, "--preset", preset, "--dry-run", "--exclusive") == 0
    plan = yaml.safe_load(capsys.readouterr().out.split("\n", 1)[1])
    assert plan["estimate"]["studies"] == studies
    assert not plan["optimization"]
    if preset == "quick":
        assert plan["estimate"]["scenario_points"] == 9
        assert plan["estimate"]["measurement_seconds"] == 270
    if preset == "standard":
        assert plan["estimate"]["scenario_points"] == 5
        assert plan["estimate"]["measurement_seconds"] == 450
    if preset == "full":
        assert plan["budget"] == {"duration": 90, "min_requests": 8, "eval_limit": 6}
    if preset == "soak":
        assert plan["budget"]["duration"] == 28800


def test_statistical_bounds():
    assert upper95(0, 100) == pytest.approx(0.029513, abs=0.00001)
    assert upper95(1, 2) == pytest.approx(0.95**0.5)
    assert upper95(0, 149) < 0.02 < upper95(0, 148)
    cases = [dict(id=str(i), category="a") for i in range(300)]
    base = {c["id"]: dict(ok=True, error=None) for c in cases}
    rows = [dict(probe=c["id"], correct=True, phase="measure", finish="stop", error=None) for c in cases]
    assert paired(cases, base, rows, 2, 300)["a"]["status"] == "pass"
    for row in rows[1:]:
        base[row["probe"]]["ok"] = row["correct"] = False
    assert paired(cases, base, rows, 2, 300)["a"]["status"] == "fail"
    points = [dict(stage="scan", valid=True, output_tps=100 + i, goodput=i + 1) for i in range(4)]
    assert not plateau(points)
    assert plateau([{**x, "goodput": 1} for x in points])


def test_poisson_ideal_and_missing(cfg):
    from test_analysis import row

    for rate in (1, 2, 4):
        for seed in range(100):
            times = [t for t in plan_offsets(rate, "poisson", 200, seed) if t < 30]
            rows = [row(t, lag_ms=0) for t in times]
            point = analyze(cfg, "open", rate, rows, 0, 30, [], 1, scheduled=len(times))
            assert point["valid"] and point["schedule_delta"] == 0
        assert not analyze(cfg, "open", rate, rows[:3], 0, 30, [], 1, scheduled=len(times))["valid"]


def test_joint_gate(cfg):
    from test_analysis import row

    cfg.slo.joint_rate = 0.95
    rows = [
        row(i / 10, ttft_ms=3000 if i < 5 else 50, tpot_ms=80 if 5 <= i < 10 else 5) for i in range(100)
    ]
    r = analyze(cfg, "closed", 1, rows, 0, 10, [], 100)
    assert r["joint_rate"] == 0.90 and not r["passed"] and r["reasons"] == ["short_chat 联合达标率"]


@pytest.mark.parametrize("mode,load", [("closed", 2), ("open", 20)])
def test_exact_and_reproducible(cfg, server, tmp_path, mode, load):
    cfg.performance.exact_requests = cfg.quick.min_requests = 5
    cfg.performance.warmup.enabled = False
    cfg.performance.open.arrival = "poisson"
    for name in ("a", "b"):
        result = run_point(
            cfg, tmp_path / name, "short_chat", "default", "low_reuse", mode, load, cfg.quick
        )
        assert result["requests"] == 5 and result["passed"] and result["client"]["samples"]
        if mode == "open":
            assert result["scheduled"] == 5
    # Concurrent sockets may reach the test server in either order.
    from modelbench.workloads import Workload

    work = Workload(cfg, "short_chat", "default", "low_reuse", ["short_chat", mode, load, "scan", 42])
    expected = sorted(json.dumps(work.build(i)[1], sort_keys=True) for i in range(5))
    for batch in (server.bodies[:5], server.bodies[5:]):
        assert sorted(json.dumps(body, sort_keys=True) for body in batch) == expected


def test_cli_workflow(monkeypatch, tmp_path, cfg, server):
    f = config(cfg, tmp_path)
    assert call(monkeypatch, "doctor", "-c", f) == 0
    assert call(monkeypatch, "verify", "-c", f, "--suite", "vision") == 1
    assert call(monkeypatch, "history") == 0
    assert call(monkeypatch, "report", "--latest") == 0
    assert (
        call(
            monkeypatch,
            "run",
            "-c",
            f,
            "--preset",
            "smoke",
            "--no-exclusive",
            "--requests",
            "3",
            "--warmup",
            "off",
        )
        == 1
    )
    folders = sorted((tmp_path / "results").iterdir(), key=lambda x: x.stat().st_mtime_ns)
    data = read(folders[-1] / "summary.json")
    assert data["manifest"]["state"] == "issues" and not data["acceptance"]["qualified"]
    assert data["points"][0]["requests"] == 3 and data["studies"][0]["recommended"] is None
    assert data["plan"]["estimate"]["studies"] == 1 and data["environment"]["client"]["identity"]


def test_dataset_hash_and_threshold(monkeypatch, cfg, tmp_path, server):
    path = tmp_path / "custom.jsonl"
    case = dict(prompt="2+2", category="math", expected="4")
    path.write_text(json.dumps(case))
    cfg.evaluation.business_file = path
    f = config(cfg, tmp_path)
    before = input_state(cfg, False, True, None)
    path.touch()
    assert input_state(cfg, False, True, None) == before
    assert call(monkeypatch, "eval", "-c", f, "--dataset", path, "--min-score", ".8") == 1
    path.write_text(json.dumps(dict(case, expected="3")))
    assert input_state(cfg, False, True, None) != before
    assert call(monkeypatch, "eval", "-c", f, "--dataset", path, "--min-score", ".8") == 0


def test_time_limit(monkeypatch, cfg, tmp_path, server):
    assert call(monkeypatch, "perf", "-c", config(cfg, tmp_path), "--max-time", "0.16s") == 124
    root = next((tmp_path / "results").iterdir())
    assert read(root / "manifest.json")["state"] == "interrupted"


def test_profiles_traffic(cfg, server, tmp_path):
    from modelbench.traffic import PATTERNS, offsets

    for pattern in PATTERNS:
        times = offsets(pattern, 100, 30, 5000)
        assert times == sorted(times) and times[0] == 0 and times[-1] > 30
    cfg.quick.duration = 0.62
    cfg.performance.warmup.enabled = False
    cfg.performance.open.traffic = "recovery"
    r = run_point(cfg, tmp_path, "short_chat", "default", "low_reuse", "open", 40, cfg.quick)
    assert r["valid"] and r["scheduled"] == r["requests"]
    assert len(r["segments"]) == 3
    assert [s["target_rps"] for s in r["segments"]] == [10, 40, 10]
    assert r["segments"][1]["n"] > r["segments"][0]["n"]


def test_dcgm(cfg):
    import httpx

    from modelbench.monitor import hardware, summarize

    cfg.target.hardware_url = "http://localhost/metrics"
    resp = 'DCGM_FI_DEV_GPU_UTIL{gpu="0"} 78\nDCGM_FI_DEV_GPU_UTIL{gpu="1"} 93\nDCGM_FI_DEV_GPU_TEMP 64\n'
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, text=resp))) as http:
        m = hardware(http, cfg)
    assert summarize([{"t": 1, **m}], 0, 2)["gpu_util_pct_max"] == 93


def test_business_pairs(cfg, tmp_path):
    from modelbench.quality import probes

    cfg.optimization.business_probes = True
    cfg.evaluation.business_file = tmp_path / "questions.jsonl"
    cfg.evaluation.business_file.write_text(
        "".join(
            json.dumps(dict(category=cat, prompt=f"题{i}", expected="3")) + "\n"
            for cat in ("a", "b")
            for i in range(3)
        )
    )
    assert [x["category"] for x in probes(cfg, 2, "default", "mixed")] == ["a", "b", "a", "b"]
    with pytest.raises(ValueError):
        probes(cfg, 4, "default", "mixed")


def test_soak_metrics(cfg, tmp_path, server, monkeypatch):
    assert (
        call(monkeypatch, "soak", "-c", config(cfg, tmp_path), "--duration", "0.5s", "--warmup", "off") == 0
    )
    data = read(next((tmp_path / "results").glob("*/summary.json")))
    assert len(data["points"][0]["segments"]) == 3 and data["studies"][0]["capacity"] is None


def test_offline_bundle(cfg, tmp_path, monkeypatch, server):
    from modelbench.bundle import build, validate

    root = tmp_path / "pack"
    cfg.evaluation.business_file = tmp_path / "questions.jsonl"
    cfg.evaluation.business_file.write_text(
        json.dumps(dict(category="计算", prompt="1+2", expected="3")) + "\n"
    )
    build(cfg, root)
    assert validate(root) == ["business"]
    assert call(monkeypatch, "eval", "-c", config(cfg, tmp_path), "--bundle", root, "--min-score", "1") == 0
    (root / "business.jsonl").write_text("bad")
    with pytest.raises(ValueError, match="SHA256"):
        validate(root)


def test_compare_targets(tmp_path):
    from modelbench.report import recent_pair
    from modelbench.util import dump

    for name, kind in [("left", "run"), ("right", "run"), ("right", "perf")]:
        folder = tmp_path / (name + kind)
        dump(folder / "manifest.json", dict(command=kind, state="finished", target=name))
        dump(folder / "summary.json", {})
    assert recent_pair(tmp_path, ["left", "right"]) == (tmp_path / "leftrun", tmp_path / "rightrun")


def test_local_only(cfg, server, tmp_path, monkeypatch):
    assert call(monkeypatch, "doctor", "-c", config(cfg, tmp_path), "--local") == 0
    assert server.bodies == []
    assert read(next((tmp_path / "results").glob("*/environment.json")))["local_only"]
    assert (
        call(
            monkeypatch,
            "run",
            "-c",
            config(cfg, tmp_path),
            "--preset",
            "standard",
            "--dry-run",
            "--no-exclusive",
            "--warmup",
            "off",
        )
        == 0
    )
    assert server.bodies == []


def test_admission_and_exposure(cfg):
    from test_analysis import row

    from modelbench.analysis import select

    events = [row(i / 10) for i in range(10)]
    r = analyze(cfg, "open", 10, events, 0, 2, [], 1, scheduled=10)
    assert r["valid"] and r["passed"]
    assert select([r])["capacity"] is None


def test_steady_poisson_windows(cfg):
    from modelbench.analysis import stable

    samples = [dict(n=n, planned=n, rps=n / 15, waiting=None, active=1, latency=100) for n in (10, 24, 15)]
    assert stable(samples, cfg.performance.warmup)
    samples[-1]["planned"] = 40
    assert not stable(samples, cfg.performance.warmup)


def test_auto_tokenizer_selection(monkeypatch, tmp_path):
    library = tmp_path / "models"
    monkeypatch.setenv("MODELBENCH_TOKENIZER_ROOT", str(library))
    model = "Qwen/Qwen3-8B"

    def select(*args):
        return resolve(parse_args(["check", "--model", model, *args])).target

    (library / "Qwen3-8B-Instruct").mkdir(parents=True)
    assert select().tokenizer_path is None
    local = library / "qwen3_8b"
    local.mkdir()
    assert select().tokenizer_path == local
    assert not select().trust_local_tokenizer
    second = library / "models--Qwen--Qwen3-8B/snapshots/123"
    second.mkdir(parents=True)
    (second / "tokenizer_config.json").write_text("{}")
    with pytest.raises(ValueError, match="多个分词器"):
        select()
    assert select("--tokenizer", str(second)).tokenizer_path == second
    local.rmdir()
    assert select().tokenizer_path == second
    flat = tmp_path / "tokenizers/Qwen3-8B"
    flat.mkdir(parents=True)
    assert select().tokenizer_path == flat
    nested = tmp_path / "tokenizers" / model
    nested.mkdir(parents=True)
    assert select().tokenizer_path == nested


def test_time_breakdown(monkeypatch, capsys):
    assert call(monkeypatch, "run", "--preset", "full", "--model", "Qwen3-8B", "--dry-run") == 0
    estimate = yaml.safe_load(capsys.readouterr().out.split("\n", 1)[1])["estimate"]
    assert sum(estimate["time_budget_seconds"].values()) == estimate["measurement_seconds"]
    assert estimate["estimated_hours"] == 0.375
    assert estimate["scenario_points"] == estimate["initial_points"] == 15
    assert estimate["quality_requests_per_study"] == estimate["quality_per_class"] == 0
    assert estimate["measurement_minutes"] == 22.5
    assert estimate["remaining_budget_seconds"] == 450
    assert estimate["time_budget_seconds"] == dict(scan_repeat_quality=1350, sustain=0, stability=0)
    assert call(monkeypatch, "perf", "--requests", "3", "--dry-run") == 0
    estimate = yaml.safe_load(capsys.readouterr().out.split("\n", 1)[1])["estimate"]
    assert estimate["time_budget_seconds"] is None and estimate["estimated_hours"] is None


def test_full_plan_is_bounded_and_overridable(monkeypatch, capsys, tmp_path):
    def preview(*options):
        assert (
            call(monkeypatch, "run", "--preset", "full", "--model", "Qwen3-8B", "--dry-run", *options) == 0
        )
        return yaml.safe_load(capsys.readouterr().out.split("\n", 1)[1])

    plan = preview()
    assert not plan["errors"] and not plan["optimization"]
    assert plan["limits"]["max_time_s"] == 1800 and plan["limits"]["max_point_time_s"] == 105
    assert plan["warmup"]["enabled"] and not plan["warmup"]["adaptive"]
    assert plan["closed"] == [1, 4, 8] and plan["open"] == [0.25, 0.5] and plan["arrival"] == "fixed"
    assert plan["efforts"] == ["off"] and plan["cache"] == ["low_reuse"]
    assert list(plan["workloads"]) == ["short_chat", "normal_chat", "rag"]
    assert plan["datasets"] == ["business", "general_mcq"]
    assert "thinking" in plan["functional"] and "vision" in plan["functional"]
    tk = tmp_path / "tokenizers" / "Qwen3-8B"
    tk.mkdir(parents=True)
    custom = preview("--input", "4096", "--output", "512")
    assert custom["estimate"]["scenario_points"] == 5 and not custom["errors"]
    assert preview()["datasets"] == ["business", "needle_haystack", "general_mcq"]
    monkeypatch.setenv("MODELBENCH_VARIANT", "lite")
    lite = preview("--max-model-len", 8192)
    assert lite["datasets"] == ["business", "needle_haystack"]
    assert list(lite["workloads"]) == ["short_chat", "normal_chat"]
    assert not lite["errors"]
    assert any("rag" in w for w in lite["warnings"]) and any("Lite" in w for w in lite["warnings"])
    override = preview(
        "--scene",
        "normal_chat",
        "--rate",
        "1,2",
        "--duration",
        "20s",
        "--max-time",
        "2m",
        "--repeat",
        "2",
        "--warmup",
        "off",
    )
    assert not override["closed"] and override["open"] == [1, 2]
    assert override["limits"]["max_time_s"] == 120 and not override["warmup"]["enabled"]
    assert override["estimate"]["measurement_seconds"] == 80
    assert any("max-time" in w for w in preview("--repeat", "2")["warnings"])


def test_tuning_requires_explicit_command():
    for line in ("run", "run --preset standard", "run --profile full", "perf --preset full"):
        args = parse_args((line + " --dry-run").split())
        resolve(args)
        assert not args.optimize
    args = parse_args("tune --preset standard --dry-run".split())
    cfg = resolve(args)
    assert args.optimize and cfg.full.sustain == 1800 and cfg.performance.warmup.adaptive
    with pytest.raises(SystemExit):
        parse_args("tune --preset full --dry-run".split())


def full_scan_args(cfg, tmp_path):
    return [
        "perf",
        "-c",
        config(cfg, tmp_path),
        "--preset",
        "full",
        "--no-exclusive",
        "--scene",
        "short_chat",
        "--concurrency",
        "1,2",
        "--requests",
        "3",
        "--warmup",
        "off",
    ]


def test_full_flags_one_failed_level(cfg, tmp_path, server, monkeypatch):
    from modelbench import tune

    point = tune.Study.point

    def change_slo(self, load, *pos, **kwargs):
        if load == 2:
            from modelbench.config import Limit

            self.cfg.slo.limits["short_chat"] = Limit(p95_e2e_ms=0.1)
        return point(self, load, *pos, **kwargs)

    monkeypatch.setattr(tune.Study, "point", change_slo)
    assert call(monkeypatch, *full_scan_args(cfg, tmp_path)) == 1
    data = read(next((tmp_path / "results").glob("*/summary.json")))
    assert data["manifest"]["state"] == "issues"
    assert data["scan_progress"]["passed"] == data["scan_progress"]["failed"] == 1
    assert data["studies"][0]["all_passed"] is False


def test_full_scan_and_report(cfg, tmp_path, server, monkeypatch):
    def reject_selection(*args, **kwargs):
        pytest.fail("A fixed scan should never select a candidate")

    monkeypatch.setattr("modelbench.tune.select", reject_selection)
    args = full_scan_args(cfg, tmp_path)
    assert call(monkeypatch, *args) == 0
    root = next((tmp_path / "results").iterdir())
    data = read(root / "summary.json")
    assert data["scan_progress"] == dict(
        planned=2, completed=2, valid=2, passed=2, failed=0, invalid=0, missing=0
    )
    assert not data["acceptance"]["qualified"] and "candidate" not in data["studies"][0]
    assert [r["stage"] for r in data["points"]] == ["scan", "scan"]
    html = (root / "report.html").read_text()
    assert "实测负载与达标情况" in html and "承载能力与推荐负载" not in html and "复验候选" not in html


def test_full_timeout_resume(cfg, tmp_path, server, monkeypatch):
    from modelbench import cli, tune

    old = tune.Study.point
    args = full_scan_args(cfg, tmp_path)

    def interrupt(self, load, *pos, **kwargs):
        if load == 2:
            raise cli.Deadline()
        return old(self, load, *pos, **kwargs)

    monkeypatch.setattr(tune.Study, "point", interrupt)
    assert call(monkeypatch, *args) == 124
    root = next((tmp_path / "results").iterdir())
    summary = read(root / "summary.json")
    assert summary["manifest"]["state"] == "interrupted" and summary["scan_progress"]["missing"] == 1
    assert "1 轮未完成" in (root / "report.html").read_text()
    before = len(server.bodies)
    monkeypatch.setattr(tune.Study, "point", old)
    assert call(monkeypatch, *args, "--max-time", "2m", "--resume", root) == 0
    summary = read(root / "summary.json")
    assert summary["manifest"]["state"] == "finished" and summary["scan_progress"]["passed"] == 2
    assert len(server.bodies) == before + 4
