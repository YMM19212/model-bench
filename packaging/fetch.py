"""Stage pinned Linux inputs. One curl at a time, capped below 15 decimal MB/s."""

import argparse
import hashlib
import json
import subprocess
import tarfile
import tomllib
from pathlib import Path

from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import parse_wheel_filename

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "local/docker"
REGISTRY = "https://mirror.gcr.io/v2/library/python"
MANIFESTS = {
    "arm64": "sha256:413bab3bc2e1bc14f71d29c71d145ea22d68feec25963f766508908417faec71",
    "amd64": "sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7",
}


def fetch(url, dest, digest):
    def matches(path):
        with path.open("rb") as f:
            return "sha256:" + hashlib.file_digest(f, "sha256").hexdigest() == digest

    if dest.exists() and matches(dest):
        return
    print("获取", dest.name, flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--proto",
            "=https",
            "--limit-rate",
            "10000000",
            "--connect-timeout",
            "15",
            "--max-time",
            "300",
            "--retry",
            "3",
            "--retry-all-errors",
            "-o",
            str(part),
            url,
        ],
        check=True,
    )
    if not matches(part):
        raise ValueError(f"{dest.name} SHA256 mismatch")
    part.replace(dest)


def base(arch):
    folder = CACHE / arch / "oci"
    digest = MANIFESTS[arch]

    def blob(ref, kind="blobs"):
        path = folder / "blobs/sha256" / ref.split(":")[1]
        fetch(f"{REGISTRY}/{kind}/{ref}", path, ref)
        return path

    path = blob(digest, "manifests")
    manifest = json.loads(path.read_bytes())
    config = json.loads(blob(manifest["config"]["digest"]).read_bytes())
    if config["architecture"] != arch or config["os"] != "linux":
        raise ValueError("unexpected base architecture")
    for layer in manifest["layers"]:
        blob(layer["digest"])
    name = f"modelbench-python:3.12.16-{arch}"
    index = dict(
        schemaVersion=2,
        manifests=[
            dict(
                mediaType=manifest["mediaType"],
                size=path.stat().st_size,
                digest=digest,
                annotations={
                    "org.opencontainers.image.ref.name": name,
                    "io.containerd.image.name": "docker.io/library/" + name,
                },
            )
        ],
    )
    (folder / "index.json").write_text(json.dumps(index))
    (folder / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')

    # Classic Docker image stores need a Docker archive manifest. Both formats
    # can reference the same verified OCI blobs, including compressed layers.
    def blob_name(obj):
        return "blobs/sha256/" + obj["digest"].split(":")[1]

    docker_manifest = [
        {
            "Config": blob_name(manifest["config"]),
            "RepoTags": [name],
            "Layers": [blob_name(layer) for layer in manifest["layers"]],
        }
    ]
    (folder / "manifest.json").write_text(json.dumps(docker_manifest))
    with tarfile.open(folder.parent / "python.tar", "w") as tar:
        for item in folder.iterdir():
            tar.add(item, arcname=item.name)
    subprocess.run(["docker", "load", "-i", str(folder.parent / "python.tar")], check=True)
    if subprocess.run(["docker", "image", "inspect", name], stdout=subprocess.DEVNULL).returncode:
        subprocess.run(["docker", "tag", digest, name], check=True)
    subprocess.run(["docker", "image", "inspect", "--format", "{{.Architecture}}", name], check=True)


def packages(arch):
    cpu = {"amd64": "x86_64", "arm64": "aarch64"}[arch]
    platforms = [f"manylinux_2_{v}_{cpu}" for v in range(36, 16, -1)] + ["manylinux2014_" + cpu]
    tags = set(cpython_tags((3, 12), platforms=platforms)) | set(
        compatible_tags((3, 12), platforms=platforms)
    )
    deps = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    folder = CACHE / arch / "wheels"
    files = []
    for dep in deps:
        if dep["name"] in {"modelbench", "ruff", "pytest", "pluggy", "iniconfig", "httpx2-jsfetch"}:
            continue

        def name(item):
            return item["url"].split("/")[-1]

        item = next(
            (w for w in dep.get("wheels", []) if parse_wheel_filename(name(w))[-1] & tags), dep.get("sdist")
        )
        fetch(item["url"], folder / name(item), item["hash"])
        files.append(name(item))
    (folder.parent / "packages.txt").write_text("\n".join(sorted(files)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=MANIFESTS)
    parser.add_argument("stage", choices=["base", "packages", "all"], default="all", nargs="?")
    args = parser.parse_args()
    if args.stage in ("all", "base"):
        base(args.arch)
    if args.stage in ("all", "packages"):
        packages(args.arch)
