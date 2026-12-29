"""End-to-end offline Docker check with a local OpenAI-compatible test double."""

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

root_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root_dir))
from modelbench.config import load_config  # noqa: E402
from modelbench.workloads import count_prompt, get_tokenizer  # noqa: E402

tmp = tempfile.TemporaryDirectory(dir=root_dir / "local", prefix="docker smoke ")
home = Path(tmp.name)
for folder in ("configs", "results", "fonts", "datasets", "tokenizers"):
    (home / folder).mkdir()
shutil.copyfile(root_dir / "packaging/default.yaml", home / "configs/default.yaml")
shutil.copytree(
    root_dir / "local/qwen4", home / "tokenizers/qwen4", ignore=shutil.ignore_patterns("__pycache__")
)
host = "host.docker.internal" if platform.system() == "Darwin" else "127.0.0.1"
cfg = load_config(home / "configs/default.yaml")
tk = get_tokenizer(cfg)
calls = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, body, stream=False):
        out = body.encode() if stream else json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-type", "text/event-stream" if stream else "application/json")
        self.send_header("Content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_GET(self):
        self.reply(dict(data=[dict(id=cfg.target.model)]))

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        n = count_prompt(tk, req)
        calls.append((n, req["max_tokens"], self.headers.get("Authorization") == "Bearer mock-test"))
        st = req.get("stream")
        response = "春天 & SQL-17" if "SQL-17" in str(req) else "3"
        completion = req.get("min_tokens", min(4, req["max_tokens"]))
        usage = dict(prompt_tokens=n, completion_tokens=completion, total_tokens=n + completion)
        msg = dict(role="assistant", content=response)
        time.sleep(0.035)
        id = str(uuid.uuid4())
        if not st:
            self.reply(
                dict(
                    id=id,
                    choices=[dict(index=0, message=msg, finish_reason="stop")],
                    usage=usage,
                    model=cfg.target.model,
                    created=0,
                    object="chat.completion",
                )
            )
        else:
            frames = [
                dict(id=id, choices=[dict(index=0, delta=chunk, finish_reason=end)])
                for chunk, end in [
                    (dict(role="assistant"), None),
                    (dict(content=response), None),
                    ({}, "stop"),
                ]
            ]
            frames.append(dict(id=id, choices=[], usage=usage))
            self.reply(
                "".join("data: " + json.dumps(v) + "\n\n" for v in frames) + "data: [DONE]\n\n", True
            )


http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=http.serve_forever, daemon=True).start()


def run(*args, full=False, api=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MODELBENCH_")}
    env.update(MODEL_API_KEY="mock-test", MODELBENCH_HOME=str(home))
    variant = "full" if full else "lite"
    env["MODELBENCH_IMAGE"] = os.environ.get(
        f"MODELBENCH_{variant.upper()}_IMAGE", f"model-bench:{variant}"
    )
    flags = (
        ["--base-url", f"http://{host}:{http.server_port}/v1", "--api-key-env", "MODEL_API_KEY"]
        if api
        else []
    )
    subprocess.run([str(root_dir / "packaging/model-bench"), *args, *flags], env=env, check=True)


root = home / "custom output"
run(
    "target",
    "add",
    "hybrid",
    "--model",
    "Qwen3-8B",
    "--url",
    f"http://{host}:{http.server_port}/v1",
    api=False,
)
run("target", "use", "hybrid", api=False)
run("run", "--preset", "quick", "--dry-run", api=False)
run("target", "reset", api=False)
run("doctor", "--local", api=False)
run("doctor")
run("run", "--preset", "smoke", "--requests", "4", "--warmup", "2")
smoke = next(
    path
    for path in (home / "results").glob("*/summary.json")
    if json.loads(path.read_text())["manifest"]["preset"] == "smoke"
)
summary = json.loads(smoke.read_text())
assert (
    summary["counts"] == {"PASS": 4}
    and summary["points"][0]["requests"] == 4
    and not summary["acceptance"]["qualified"]
)
run("perf", "--preset", "prefill", "--requests", "3", "--warmup", "off")
assert {1024, 4096, 8192, 16384} <= {n for n, o, auth in calls if o == 1}
run("report", "--latest", api=False)
run(
    "--input",
    "4096",
    "--output",
    "512",
    "--duration",
    "0.7",
    "--min-requests",
    "2",
    "--warmup",
    "2",
    "--output-dir",
    root,
    "--repetitions",
    "2",
)
assert (4096, 512, True) in calls and all(row[2] for row in calls)
d = max(root.iterdir(), key=lambda d: d.stat().st_mtime)
assert len(list(d.rglob("benchmark_data.db"))) == 2 and (d / "report.html").stat().st_size > 1000000
run(
    "perf",
    "--mode",
    "open",
    "--input",
    "1024",
    "--output",
    "128",
    "--fixed-output",
    "--duration",
    "1",
    "--min-requests",
    "2",
    "--warmup",
    "off",
    "--rate",
    "5",
    "--arrival",
    "fixed",
)
assert (1024, 128, True) in calls
run("verify", "--suite", "protocol,streaming")
run("report", d, api=False)
run("compare", d, d, "--output", root / "comparison.html", api=False)
run("eval", "--datasets", "general_mcq", full=True)
http.shutdown()
http.server_close()
assert (root / "comparison.html").exists()
assert not any(b"mock-test" in path.read_bytes() for path in home.rglob("*") if path.is_file())
tmp.cleanup()
print("SUCCESS", len(calls))
