import sys
from pathlib import Path

import pytest
import yaml

from modelbench.options import parse_args, resolve
from modelbench.tune import selection_scope

DEFAULT = Path(__file__).parents[1] / "packaging/default.yaml"


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setenv("MODELBENCH_CONFIG", str(DEFAULT))
    monkeypatch.setattr(sys, "argv", ["model-bench"])


def test_one_point_by_default():
    args = parse_args(["--input", "4096", "--output", "512"])
    cfg = resolve(args)
    assert args.command == "perf" and args.mode == "closed"
    assert cfg.performance.workloads == ["tokens_4096_512"]
    assert cfg.performance.closed.levels == [1]
    assert cfg.generation.reasoning_effort == ["off"]
    assert cfg.performance.data_mode == "natural"
    assert cfg.target.tokenizer_path == DEFAULT.parents[1] / "tokenizers/qwen4"
    assert cfg.performance.warmup.adaptive and not cfg.target.exclusive


def test_overrides_and_matrix(tmp_path, monkeypatch):
    path = tmp_path / "other.yaml"
    path.write_text(yaml.safe_dump({"target": {"model": "yaml", "base_url": "https://example.org/v1"}}))
    monkeypatch.chdir(tmp_path)
    args = parse_args(
        "-c other.yaml --model override --input 128,256 --output 32,64 --rate 1,1.5 --arrival fixed --warmup 4 --duration 7 --repetitions 3 --ttft 765 --tpot 33 --tokenizer ./tk --output-dir out".split()
    )
    cfg = resolve(args)
    assert cfg.target.model == "override" and cfg.target.model_profile == "openai"
    assert cfg.target.tokenizer_path == tmp_path / "tk" and args.output_dir == Path("out")
    assert args.mode == "open" and cfg.quick.duration == 7
    p = cfg.performance
    assert len(p.workloads) == 4 and p.scan_repetitions == 3
    assert p.open.rates == [1, 1.5] and p.open.arrival == "fixed"
    assert not p.warmup.adaptive and p.warmup.min_requests == 4
    for name in p.workloads:
        lim = cfg.slo.limit(name)
        assert (lim.p95_ttft_ms, lim.p95_tpot_ms, lim.p95_e2e_ms) == (765, 33, 40000)


def test_no_yaml(monkeypatch):
    monkeypatch.delenv("MODELBENCH_CONFIG")
    args = parse_args("--model small --input 512 --dry-run".split())
    assert resolve(args).shape("tokens_512_512").output_tokens == 512
    with pytest.raises(ValueError, match="分词器"):
        resolve(parse_args("--model small --input 512".split()))
    with pytest.raises(ValueError, match="目标模型"):
        resolve(parse_args(["check"]))


def test_tuning_requires_exclusive_and_respects_limits():
    args = parse_args("tune --input 1024 --max-concurrency 16 --max-rate 3 --repetitions 4".split())
    cfg = resolve(args)
    with pytest.raises(ValueError, match="独占"):
        selection_scope(cfg, "quick", None, None, None, True)
    args.exclusive = True
    cfg = resolve(args)
    assert cfg.optimization.rounds("quick") == 4
    assert cfg.performance.closed.max_concurrency == 16
    assert cfg.performance.open.max_rate == 3
    assert selection_scope(cfg, "quick", None, None, None, True) == (["tokens_1024_512"], ["closed"])


@pytest.mark.parametrize(
    "line",
    [
        "--input 524288 --output 1",
        "--mode open --concurrency 4",
        "--mode closed --rate 1",
        "--input 1024 --scene rag",
        "--input 1024 --no-stream --ttft 50",
        "--concurrency 1024",
        "--rate nan",
        "tune --profile full --repetitions 1",
        "--suite replay --input 512",
        "--warmup -1",
    ],
)
def test_bad_flags(line):
    with pytest.raises(ValueError):
        resolve(parse_args(line.split()))


def test_suites_and_variant(monkeypatch):
    monkeypatch.setenv("MODELBENCH_VARIANT", "lite")
    assert resolve(parse_args(["verify", "--suite", "tool_call,vision"])).functional.suites == [
        "tool_call",
        "vision",
    ]
    assert resolve(parse_args(["eval", "--datasets", "business"])).evaluation.datasets == ["business"]
    with pytest.raises(ValueError, match="Full"):
        resolve(parse_args(["eval", "--datasets", "general_mcq"]))
    monkeypatch.setenv("MODELBENCH_VARIANT", "full")
    assert resolve(parse_args(["eval", "--datasets", "general_mcq"])).evaluation.datasets == ["general_mcq"]


def test_legacy_and_new_outputs(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["modelbench"])
    assert parse_args(["perf", "--output", "old"]).output_dir == Path("old")
    assert parse_args(["compare", "a", "b", "--output", "out.html"]).output == Path("out.html")
    assert parse_args(["--output", "512"]).output == [512]
    assert parse_args(["--fixed-output", "--output-dir", "out"]).fixed_output
