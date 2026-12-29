"""Qwen chat-template contracts. Explicit profile overrides are for deployment aliases."""

import re

PROFILES = {
    "qwen2": ("default",),
    "qwen3": ("default", "off", "on"),
    "qwen3-instruct": ("default",),
    "qwen3-thinking": ("default",),
    "qwen4": ("default", "off", "low", "high", "xhigh"),
}


def infer(model):
    name = model.lower().split("/")[-1]
    match = re.match(r"qwen[-_]?([234])(?=$|[-_.])", name)
    if not match or any(
        part in name for part in ("embedding", "reranker", "omni", "audio", "tts", "asr", "image")
    ):
        return None
    family = "qwen" + match[1]
    if family == "qwen3":
        if "thinking" in name:
            return "qwen3-thinking"
        if "instruct" in name or "coder" in name:
            return "qwen3-instruct"
    return family


def default_effort(profile):
    return "off" if "off" in PROFILES.get(profile, ()) else "default"


def capabilities(profile, model):
    caps = {"streaming", "parameters", "usage", "multi_turn"}
    if profile in ("qwen3", "qwen3-thinking", "qwen4"):
        caps.add("thinking")
    if "-vl" in model.lower():
        caps.add("vision")
    return sorted(caps)
