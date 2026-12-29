"""Package a local subset for model-bench eval --bundle DIR."""

import argparse
from pathlib import Path

from modelbench.bundle import build, validate
from modelbench.config import load_config

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    p.add_argument("-c", "--config", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not args.check:
        if not args.config:
            p.error("需要 -c 本地配置")
        build(load_config(args.config), args.destination)
    print("校验通过", *validate(args.destination))
