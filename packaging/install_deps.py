"""Install only the lockfile artifacts selected for this Linux platform."""

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

variant = sys.argv[1]
target = Path("/opt/site")
packages = {d["name"]: d for d in tomllib.loads(Path("uv.lock").read_text())["package"]}
artifacts = {
    n.split("-")[0].replace("_", "-").lower(): n for n in Path("packages.txt").read_text().splitlines()
}
# Source distributions may have hyphens in the project name.
for name in packages:
    for f in Path("wheels").glob(name + "-[0-9]*.tar.gz"):
        artifacts[name] = f.name


def pip(*args):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--no-compile",
            "--no-index",
            "--no-deps",
            *args,
        ],
        check=True,
    )


if variant == "full":
    pip("wheels/" + artifacts["setuptools"])
    pip(
        "--no-build-isolation",
        "--use-pep517",
        "--target",
        str(target),
        *["wheels/" + f for f in Path("packages.txt").read_text().splitlines()],
    )
elif variant == "lite":
    # EvalScope imports datasets/Arrow, pandas and OpenAI even on its perf path.
    # Do not pull in the native scoring / ModelScope / web server stacks.
    roots = """datasets transformers pillow openai aiohttp colorlog docstring-parser dotenv
               editdistance filetype jinja2 jsonlines jsonschema rich tabulate plotly tiktoken
               psutil prometheus-client httpx simplejson cloudpickle more-itertools markdown""".split()
    selected = {"evalscope"}
    while roots:
        name = roots.pop()
        if name in selected or name in {"httpx2-jsfetch", "hf-xet", "kernels"}:
            continue
        selected.add(name)
        roots.extend(d["name"] for d in packages[name].get("dependencies", []))
    pip("--target", str(target), *["wheels/" + artifacts[n] for n in sorted(selected)])
else:
    raise ValueError(variant)

for package in ["numpy", "pandas", "pyarrow", "scipy", "sympy", "mpmath"]:
    for path in (target / package).rglob("tests"):
        if path.is_dir():
            shutil.rmtree(path)
if variant == "lite":
    # Offline HTML only needs Plotly's self-contained JS. Keep metadata and licenses.
    for path in (target / "plotly").iterdir():
        if path.name != "package_data" and path.is_dir():
            shutil.rmtree(path)
    for path in (target / "plotly/package_data").iterdir():
        if path.name != "plotly.min.js":
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    for path in ("pyarrow/include", "pyarrow/src", "evalscope/web", "share"):
        shutil.rmtree(target / path, ignore_errors=True)
    # Local-only workloads do not use Arrow Flight or cloud storage connectors.
    for pattern in ("*flight*", "*azure*", "*gcs*", "*s3*"):
        for path in (target / "pyarrow").glob(pattern):
            if path.is_file():
                path.unlink()
    for path in (target / "evalscope/benchmarks").iterdir():
        if path.is_dir():
            shutil.rmtree(path)
    # Keep every tokenizer and configuration class, omit neural network implementations.
    for pattern in ("modeling_*.py", "modular_*.py"):
        for path in (target / "transformers/models").rglob(pattern):
            if path.parent.name != "auto":
                path.unlink()
