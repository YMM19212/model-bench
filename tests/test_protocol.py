import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from modelbench.config import Config, load_config
from modelbench.evaluate import evaluate
from modelbench.protocol import ProtocolError, Reply
from modelbench.util import snapshot
from modelbench.verify import assert_tool, check
from modelbench.workloads import Workload, load_trace, plan_offsets, settings


def delta(**data):
    return {"id": "c", "choices": [{"delta": data}]}


def test_stream_reasoning_visible_and_usage(monkeypatch):
    now = iter(range(1, 8))
    monkeypatch.setattr("modelbench.protocol.time.perf_counter", lambda: next(now))
    r = Reply(0, True, code=200)
    r.push(delta(role="assistant"))
    r.push(delta(reasoning_content="分析"))
    r.push(delta(content="正文"))
    r.push({"choices": [{"finish_reason": "stop", "delta": {}}]})
    r.push({"choices": [], "usage": {"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8}})
    r.push("[DONE]")
    r.complete()
    assert r.first == 2 and r.visible == 3 and r.intervals == [1]
    assert not r.error and r.valid_usage()
    r.usage["prompt_tokens_details"] = {"cached_tokens": 9}
    assert not r.valid_usage()


def test_reassemble_tool_arguments():
    r = Reply(0, True, code=200)
    r.push(
        delta(
            tool_calls=[
                {"index": 0, "id": "id0", "function": {"name": "weather", "arguments": '{"city":"'}}
            ]
        )
    )
    r.push(delta(tool_calls=[{"index": 0, "function": {"arguments": '上海","days":2}'}}]))
    r.push({"choices": [{"finish_reason": "tool_calls"}]})
    r.push("[DONE]")
    r.complete()
    assert assert_tool(r)["id"] == "id0" and r.visible is None and not r.error
    with pytest.raises(ProtocolError):
        r.push("[DONE]")


@pytest.mark.parametrize(
    "bad",
    [
        {"choices": "bad"},
        {"choices": [None]},
        {"error": {}},
        {"choices": []},
        {"usage": "oops", "choices": []},
        delta(content=[42]),
    ],
)
def test_bad_stream_payload(bad):
    with pytest.raises(ProtocolError):
        Reply(0, True).push(bad)


def test_missing_done_and_reasoning_only():
    r = Reply(0, True, code=200)
    r.push(delta(reasoning="算"))
    r.finish = "length"
    r.complete()
    assert r.error == "broken_stream"
    r.error = None
    r.push("[DONE]")
    r.complete()
    assert r.error == "reasoning_only"


def test_scrub_and_replay_order(tmp_path, cfg):
    events = []
    for t in (3, 1):
        events.append(
            {
                "timestamp": t,
                "body": {
                    "headers": {"authorization": "foo"},
                    "api_key": "secret",
                    "model": "other",
                    "messages": [{"role": "user", "content": "13812345678 test@example.org Bearer ABC123"}],
                },
            }
        )
    cfg.performance.trace = tmp_path / "trace.jsonl"
    cfg.performance.trace.write_text("\n".join(map(json.dumps, events)))
    cfg.performance.trace_speed = 2
    result = load_trace(cfg)
    assert [r[0] for r in result] == [0, 1] and result[0][2]["model"] == "mock-chat"
    assert all(s not in str(result) for s in ("13812345678", "example.org", "ABC123", "secret", "headers"))
    cfg.performance.trace.write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "https://example.org/a"}}],
                    }
                ]
            }
        )
    )
    with pytest.raises(ValueError):
        load_trace(cfg)


def test_scheduling_and_cache_policies(cfg):
    assert plan_offsets(2, "fixed", 3, 1) == [0, 0.5, 1]
    p = plan_offsets(2, "poisson", 1000, 11)
    assert sorted(p) == p == plan_offsets(2, "poisson", 1000, 11) and p != plan_offsets(
        2, "poisson", 1000, 12
    )
    for cache in ["low_reuse", "shared_prefix"]:
        w = Workload(cfg, "short_chat", "default", cache, "test")
        a, b = [w.build(i)[1]["messages"][0]["content"] for i in [1, 2]]
        assert a != b and (a[:100] == b[:100]) == (cache == "shared_prefix")


def test_validation_and_offline_skip(cfg, tmp_path):
    base = snapshot(cfg)
    for patch in [{"base_url": "https://name:password@localhost"}, {"deployment": {"api_key": "secret"}}]:
        with pytest.raises(ValidationError):
            Config.model_validate({**base, "target": {**base["target"], **patch}})
    cfg.evaluation.datasets = ["ceval", "needle_haystack"]
    assert [r["status"] for r in evaluate(cfg, tmp_path, "quick")] == ["SKIP", "SKIP"]
    for path in (Path(__file__).parents[1] / "configs").glob("*.yaml"):
        assert load_config(path).target.model


def test_effort_check(cfg, server):
    cfg.target.model_profile = "qwen4"
    cfg.generation.reasoning_effort = ["off", "high"]
    assert settings(cfg, "off")["chat_template_kwargs"]["reasoning_effort"] == "off"
    env = check(cfg)
    assert env["chat_ok"] and len(server.bodies) == len(env["efforts"]) == 2


def test_dataset_metadata_is_never_deleted(tmp_path):
    from modelbench.evaluate import dataset_view

    (tmp_path / "dataset_infos.json").write_text("{}")
    (tmp_path / "test.jsonl").write_text('{"label":1}')
    with dataset_view({"dataset_id": str(tmp_path)}) as view:
        path = Path(view["dataset_id"])
        assert not (path / "dataset_infos.json").exists()
        assert (path / "test.jsonl").read_text() == '{"label":1}'
    assert (tmp_path / "dataset_infos.json").exists()


def test_open_only_selection_and_exclusive_guard(cfg):
    from modelbench.tune import selection_scope

    cfg.performance.workloads = ["short_chat", "multi_turn"]
    names, modes = selection_scope(cfg, "full", "open", None, None, False)
    assert names == ["short_chat"] and modes == ["open"]
    with pytest.raises(ValueError):
        selection_scope(cfg, "full", "open", None, ["multi_turn"], False)
    cfg.target.exclusive = False
    with pytest.raises(ValueError):
        selection_scope(cfg, "quick", "closed", None, None, True)


def test_trace_needs_timestamp_and_rejects_remote_images(cfg, tmp_path):
    cfg.performance.trace = tmp_path / "replay.jsonl"
    for case in [
        {"messages": [{"role": "user", "content": "hello"}]},
        {
            "timestamp": 0,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "https://example.org/a"}}],
                }
            ],
        },
    ]:
        cfg.performance.trace.write_text(json.dumps(case))
        with pytest.raises(ValueError):
            load_trace(cfg)


def test_tool_requires_termination_and_correct_arguments():
    from modelbench.quality import grade

    response = Reply(
        0, False, code=200, finish="stop", calls={0: {"function": {"name": "weather", "arguments": "{}"}}}
    )
    case = {"tool": "weather", "expected": {}}
    assert not grade(case, response)
    response.finish = "tool_calls"
    assert grade(case, response)
    response.calls[0]["function"]["arguments"] = "[]"
    assert not grade(case, response)
