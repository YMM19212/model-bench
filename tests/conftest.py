import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from modelbench.config import Config


@pytest.fixture
def cfg():
    return Config.model_validate(
        {
            "target": {
                "model": "mock-chat",
                "base_url": "http://127.0.0.1:1/v1",
                "timeout": 2,
                "exclusive": True,
            },
            "performance": {
                "workloads": ["short_chat"],
                "closed": {"max_concurrency": 4, "levels": [1, 2]},
                "open": {"rates": [10], "arrival": "fixed", "max_inflight": 10, "max_rate": 100},
                "max_point_seconds": 2,
                "max_requests": 100,
                "warmup": {"min_requests": 2, "adaptive": False, "max_seconds": 2},
            },
            "quick": {"duration": 0.31, "min_requests": 2, "sustain": 0.4, "eval_limit": 1},
            "optimization": {"repetitions": 1, "quality_check": False, "max_refinements": 0},
        }
    )


@pytest.fixture
def server(cfg):
    state = SimpleNamespace(
        delay=0.022, code=200, omit_done=False, bodies=[], auth=[], active=0, peak=0, output_tokens=4
    )
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send_body(self, code, content, kind="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path == "/v1/models":
                self.send_body(200, b'{"data":[{"id":"mock-chat","max_model_len":32768}]}')
            else:
                self.send_body(
                    200, b"vllm:num_requests_waiting 0\nvllm:num_requests_running 0\n", "text/plain"
                )

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            with lock:
                state.bodies.append(body)
                state.auth.append(self.headers.get("Authorization"))
                state.active += 1
                state.peak = max(state.peak, state.active)
                i = len(state.bodies)
            try:
                time.sleep(state.delay)
                if state.code != 200:
                    return self.send_body(state.code, b"{}")
                usage = {
                    "prompt_tokens": 12,
                    "completion_tokens": state.output_tokens,
                    "total_tokens": 12 + state.output_tokens,
                    "prompt_tokens_details": {"cached_tokens": 2},
                }

                def chunk(msg, finish=None):
                    key = "delta" if body["stream"] else "message"
                    return {"id": str(i), "choices": [{key: msg, "index": 0, "finish_reason": finish}]}

                if not body["stream"]:
                    obj = chunk({"role": "assistant", "content": "3"}, "stop")
                    obj["usage"] = usage
                    return self.send_body(200, json.dumps(obj).encode())
                parts = [
                    chunk({"role": "assistant"}),
                    chunk({"reasoning_content": "推理"}),
                    chunk({"content": "3"}),
                    chunk({}, "stop"),
                    {"id": str(i), "choices": [], "usage": usage},
                ]
                frames = ": ping\r\n\r\n" + "".join(
                    "data: " + json.dumps(x, ensure_ascii=False) + "\r\n\r\n" for x in parts
                )
                if not state.omit_done:
                    frames += "data: [DONE]\r\n\r\n"
                self.send_body(200, frames.encode(), "text/event-stream")
            finally:
                with lock:
                    state.active -= 1

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    cfg.target.base_url = f"http://127.0.0.1:{http.server_port}/v1"
    worker = threading.Thread(target=http.serve_forever, args=(0.01,), daemon=True)
    worker.start()
    try:
        yield state
    finally:
        http.shutdown()
        http.server_close()
        worker.join()
