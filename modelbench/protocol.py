"""Strict Chat Completions parser used by functional checks and the EvalScope adapter."""

import json
import time
from dataclasses import dataclass, field

import httpx


class ProtocolError(ValueError):
    pass


def require(value, message):
    if not value:
        raise ProtocolError(message)


@dataclass
class Reply:
    start: float
    stream: bool
    code: int = 0
    end: float = 0
    first: float | None = None
    visible: float | None = None
    last: float | None = None
    intervals: list = field(default_factory=list)
    text: str = ""
    reasoning: str = ""
    calls: dict = field(default_factory=dict)
    finish: str | None = None
    usage: dict = field(default_factory=dict)
    done: bool = False
    error: str | None = None
    events: int = 0
    identifier: str | None = None
    role: str | None = None
    mtp: dict = field(default_factory=dict)

    def push(self, payload):
        now = time.perf_counter()
        require(not self.done, "event_after_done")
        if payload == "[DONE]":
            self.done = True
            return
        if isinstance(payload, str):
            payload = json.loads(payload)
        require(
            isinstance(payload, dict) and "error" not in payload and payload.get("object") != "error",
            "stream_error",
        )
        self.events += 1
        identifier = payload.get("id")
        require(
            not identifier or not self.identifier or identifier == self.identifier, "changed_request_id"
        )
        self.identifier = self.identifier or identifier
        if payload.get("usage"):
            usage = payload["usage"]
            require(
                isinstance(usage, dict) and isinstance(usage.get("prompt_tokens_details") or {}, dict),
                "invalid_usage",
            )
            self.usage = usage
        metrics = payload.get("metrics") or {}
        if isinstance(metrics, dict) and isinstance(metrics.get("speculative_decoding"), dict):
            self.mtp = metrics["speculative_decoding"]
        choices = payload.get("choices")
        if choices == [] and "usage" in payload:
            return
        require(isinstance(choices, list) and len(choices) == 1, "invalid_choices")
        ch = choices[0]
        require(isinstance(ch, dict) and ch.get("index", 0) == 0, "invalid_choice")
        msg = ch.get("delta" if self.stream else "message") or {}
        require(isinstance(msg, dict), "invalid_message")
        self.role = msg.get("role") or self.role
        text = msg.get("content") or ""
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        require(isinstance(text, str) and isinstance(reasoning, str), "invalid_content")
        self.text += text
        self.reasoning += reasoning
        tools = msg.get("tool_calls") or []
        require(isinstance(tools, list), "invalid_tools")
        observable = False
        for j, call in enumerate(tools):
            require(
                isinstance(call, dict) and call.get("type", "function") in (None, "function"),
                "invalid_tool_call",
            )
            idx = call.get("index", j)
            require(type(idx) is int and idx >= 0, "invalid_tool_index")
            data = self.calls.setdefault(
                idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
            )
            if call.get("id"):
                data["id"] = call["id"]
            for key in ("name", "arguments"):
                part = (call.get("function") or {}).get(key) or ""
                observable = observable or bool(part)
                data["function"][key] += part
        if self.stream and (text or reasoning or observable):
            if self.first is None:
                self.first = now
            if text and self.visible is None:
                self.visible = now
            if self.last is not None:
                self.intervals.append(now - self.last)
            self.last = now
        if ch.get("finish_reason"):
            require(isinstance(ch["finish_reason"], str), "invalid_finish_reason")
            self.finish = ch["finish_reason"]

    def complete(self):
        self.end = time.perf_counter()
        if self.error:
            return
        if self.code != 200:
            self.error = f"http_{self.code}"
        elif self.stream and not self.done:
            self.error = "broken_stream"
        elif not self.finish:
            self.error = "missing_finish_reason"
        elif self.finish not in ("stop", "length", "tool_calls", "function_call"):
            self.error = "finish_" + str(self.finish)[:24]
        elif not (self.text.strip() or self.calls):
            self.error = "reasoning_only" if self.reasoning else "empty"
        elif self.finish == "tool_calls" and not self.calls:
            self.error = "missing_call"

    def message(self):
        result = {"role": "assistant", "content": self.text}
        if self.calls:
            result["tool_calls"] = list(self.calls.values())
        if self.reasoning:
            result["reasoning"] = self.reasoning
        return result

    def valid_usage(self):
        u = self.usage
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        return (
            all(
                type(u.get(k)) is int and u[k] >= 0
                for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            )
            and u["prompt_tokens"] + u["completion_tokens"] == u["total_tokens"]
            and (cached is None or type(cached) is int and 0 <= cached <= u["prompt_tokens"])
        )


def client(cfg):
    key = cfg.target.key()
    return httpx.Client(
        timeout=cfg.target.timeout,
        trust_env=False,
        headers={"Authorization": "Bearer " + key} if key else {},
    )


def request(http, cfg, body):
    result = Reply(time.perf_counter(), bool(body.get("stream")))
    try:
        with http.stream("POST", cfg.target.url, json=body) as response:
            result.code = response.status_code
            if result.code == 200:
                if result.stream:
                    require(
                        "text/event-stream" in response.headers.get("content-type", ""),
                        "invalid_stream_type",
                    )
                    parts = []
                    for line in response.iter_lines():
                        if line.startswith("data:"):
                            parts.append(line[5:].strip())
                        if not line and parts:
                            result.push("".join(parts))
                            parts = []
                    if parts:
                        result.push("".join(parts))
                else:
                    response.read()
                    result.push(response.json())
    except ProtocolError as e:
        result.error = str(e)
    except httpx.TimeoutException:
        result.error = "timeout"
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as e:
        result.error = type(e).__name__
    result.complete()
    return result
