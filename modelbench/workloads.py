"""Build reproducible requests without reusing the measured prompt during warm-up."""

from __future__ import annotations

import base64
import functools
import io
import json
import math
import os
import random
import re
import sys
import types
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .util import fingerprint, jsonl


def user(text):
    return {"role": "user", "content": text}


def settings(cfg, effort, stream=None):
    g = cfg.generation
    body = {"model": cfg.target.model, "stream": g.stream if stream is None else stream}
    if body["stream"] and "usage" in cfg.target.capabilities:
        body["stream_options"] = {"include_usage": True}
    if cfg.target.model_profile == "qwen4":
        thinking = effort != "off"
        body.update(
            temperature=1.0 if thinking else 0.7,
            top_p=0.95 if thinking else 0.8,
            top_k=20,
            presence_penalty=0.0 if thinking else 1.5,
        )
        if effort != "default":
            body["chat_template_kwargs"] = {
                "reasoning_effort": effort,
                "preserve_thinking": g.preserve_thinking,
            }
    elif cfg.target.model_profile == "qwen3" and effort != "default":
        body["chat_template_kwargs"] = {"enable_thinking": effort == "on"}
    elif effort != "default":
        body["reasoning_effort"] = effort
    if g.send_seed:
        body["seed"] = g.seed
    if g.temperature is not None:
        body["temperature"] = g.temperature
    return body


@functools.lru_cache(maxsize=3)
def tokenizer(path, profile, trust):
    if not path:
        return None
    path = Path(path).resolve()
    if not path.is_dir():
        raise ValueError(f"找不到本地分词器 {path}")
    if profile == "qwen4" and trust and (path / "tokenization_qwen4.py").exists():
        # The HF dynamic loader imports optional grammar backends. The local class
        # only needs them when its grammar-specific method is explicitly invoked.
        package = "mb_tokenizer_" + fingerprint(str(path))[:12]
        module = types.ModuleType(package)
        module.__path__ = [str(path)]
        sys.modules[package] = module
        from importlib import import_module

        cls = import_module(package + ".tokenization_qwen4").Qwen4Tokenizer
    else:
        from transformers import AutoTokenizer as cls
    return cls.from_pretrained(str(path), local_files_only=True, trust_remote_code=trust)


def get_tokenizer(cfg):
    t = cfg.target
    return tokenizer(t.tokenizer_path, t.model_profile, t.trust_local_tokenizer)


def count_prompt(tk, body):
    opts = dict(body.get("chat_template_kwargs", {}))
    if body.get("tools"):
        opts["tools"] = body["tools"]
    out = tk.apply_chat_template(body["messages"], tokenize=True, add_generation_prompt=True, **opts)
    return len(out["input_ids"] if hasattr(out, "keys") else out)


@functools.lru_cache(maxsize=12)
def picture(label="5831", size=1024, table=False):
    im = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(im)
    if table:
        d.rectangle((100, 260, 924, 760), outline="black", width=4)
        d.line((512, 260, 512, 760), fill="black", width=4)
        d.line((100, 510, 924, 510), fill="black", width=4)
        for x, y, text in [(305, 385, "A"), (710, 385, "B"), (305, 635, "19"), (710, 635, label)]:
            d.text((x, y), text, anchor="mm", fill="black", font=ImageFont.load_default(size=98))
    else:
        font = ImageFont.load_default(size=size // 5)
        if not label.isascii():
            path = cjk_font()
            if not path:
                raise ValueError("缺少中文字体，请设置 MODELBENCH_CJK_FONT")
            font = ImageFont.truetype(path, size=size // 6)
        d.text((size // 2, size // 2), label, anchor="mm", fill="black", font=font)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()},
    }


def cjk_font():
    return next(
        (
            p
            for p in (
                os.getenv("MODELBENCH_CJK_FONT"),
                "/System/Library/Fonts/STHeiti Light.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "C:/Windows/Fonts/msyh.ttc",
            )
            if p and Path(p).is_file()
        ),
        None,
    )


DOCUMENT = (
    "街道服务中心收到居民关于小区道路积水的反馈，安排排水班组核对管网，并在处理后进行现场回访。"
    "档案记录显示，图书馆本周将延长阅览区开放时间，周六上午开展面向居民的阅读活动。"
    "交通管理部门完成了公交线路优化评估，计划增加早晚高峰时段的班次，并跟踪乘客意见。"
    "社区卫生服务站开设预约窗口，向老年居民介绍线上办理流程并提供必要帮助。"
    "技术人员记录设备运行状态，对异常告警进行复核，并将处理结果归入维护台账。"
)
TASKS = {
    "short_chat": "以居民的口吻提出一个简短问题并回答。",
    "normal_chat": "归纳材料中的事件并给出处理建议。",
    "rag": "依据材料回答道路积水由谁处理，列出依据。",
    "long_document": "按部门提取事项、措施与结果，输出结构化摘要。",
    "long_output": "写一份详尽的服务保障方案，涵盖人员、预算、排期和验收，尽量展开各部分。",
    "thinking": "比较这些服务措施，推导资源冲突并给出优先级及其理由。",
    "vision": "识别图中的数字并用一句话描述图片。",
}


def fit_text(tk, base, n, prefix, suffix, corpus):
    """Fit the entire rendered chat, including the model's special tokens."""
    if tk is None:
        return prefix + (corpus * ((n // len(corpus)) + 1))[: max(0, n - len(prefix + suffix))] + suffix

    def length(text):
        return count_prompt(tk, {**base, "messages": [user(text)]})

    overhead = length(prefix + suffix)
    if overhead > n:
        raise ValueError(f"输入预算 {n} 小于提示和对话模板开销 {overhead}")
    part = tk.encode(corpus, add_special_tokens=False)
    if not part:
        raise ValueError("语料为空")
    ids = part * (n // len(part) + 2)
    k = n - overhead
    for _ in range(10):
        text = prefix + tk.decode(ids[:k]).rstrip("\ufffd") + suffix
        diff = n - length(text)
        if not diff:
            return text
        if 0 < diff < 8:
            candidate = text + "1" * diff
            if length(candidate) == n:
                return candidate
        k = max(0, k + diff)
    raise ValueError(f"分词器未能对齐到 {n} tokens，检查模板")


class Workload:
    def __init__(self, cfg, scene, effort, cache, run_key):
        self.cfg, self.scene, self.effort, self.cache = cfg, scene, effort, cache
        self.base = settings(cfg, effort)
        self.tk = get_tokenizer(cfg)
        self.salt = fingerprint([run_key, cfg.generation.seed])[:12]
        self.corpus = (
            cfg.performance.corpus.read_text(encoding="utf-8").strip()
            if cfg.performance.corpus
            else DOCUMENT
        )
        if not self.corpus:
            raise ValueError("空语料")
        self.names = list(cfg.performance.mix) if scene == "mixed" else [scene]
        self.templates = {}
        for name in self.names:
            shape = cfg.shape(name)
            max_in = shape.input_tokens
            if name == "multi_turn":
                max_in += (shape.output_tokens + 80) * (cfg.performance.turns - 1)
            if max_in + shape.output_tokens > cfg.target.max_model_len:
                raise ValueError(f"{name} 输入加输出超过服务上下文上限")
            if name == "vision" and "vision" not in cfg.target.capabilities:
                raise ValueError("未声明视觉能力")
            if (
                cfg.performance.data_mode == "fixed" or name in ("128k", "256k", "near_limit")
            ) and not self.tk:
                raise ValueError("定长或超长测试需要本地 tokenizer_path")
            # Decimal digits are single tokens for Qwen. Validate substitutions for other tokenizers.
            prefix = "编号000000000000。" if cache == "low_reuse" else ""
            suffix = (
                "\n"
                + ("编号000000000000。" if not prefix else "")
                + TASKS.get(
                    name, TASKS["normal_chat"] if name.startswith("tokens_") else TASKS["long_document"]
                )
            )
            if cache == "shared_prefix":
                # Split the common material before the unique ticket, then pad to the full budget.
                n = int(shape.input_tokens * self.cfg.performance.prefix_ratio)
                if self.tk:
                    ids = self.tk.encode(self.corpus, add_special_tokens=False)
                    common = self.tk.decode((ids * (n // len(ids) + 1))[:n]).rstrip("\ufffd")
                else:
                    common = (self.corpus * (n // len(self.corpus) + 1))[:n]
                prefix = common + "编号000000000000。"
                suffix = suffix.replace("编号000000000000。", "")
            self.templates[name] = fit_text(
                self.tk, self.base, shape.input_tokens, prefix, suffix, self.corpus
            )
        self.mix = []
        if scene == "mixed":
            weights = cfg.performance.mix
            for name in weights:
                self.mix.extend([name] * max(1, round(100 * weights[name] / sum(weights.values()))))
            random.Random(cfg.generation.seed).shuffle(self.mix)

    def build(self, i):
        name = self.mix[i % len(self.mix)] if self.mix else self.scene
        shape = self.cfg.shape(name)
        ticket = f"{(int(self.salt, 16) + i * 7919) % 10**12:012d}"
        text = self.templates[name].replace("编号000000000000。", "编号" + ticket + "。", 1)
        if name == "vision":
            text = [{"type": "text", "text": text}, picture(str(1000 + i % 9000))]
        body = {**self.base, "messages": [user(text)], "max_tokens": shape.output_tokens}
        if self.cfg.performance.data_mode == "fixed":
            body.update(min_tokens=shape.output_tokens, ignore_eos=True)
        return name, body


def plan_offsets(rate, arrival, n, seed):
    """First request anchors the clock, then independent exponential inter-arrivals."""
    if arrival == "fixed":
        return [i / rate for i in range(n)]
    rng = random.Random(seed)
    t = 0
    times = []
    for _ in range(n):
        times.append(t)
        t += rng.expovariate(rate)
    return times


def scrub(v):
    if isinstance(v, dict):
        return {
            k: scrub(val)
            for k, val in v.items()
            if not re.search(
                "authorization|api[_-]?key|cookie|secret|password|access_token|headers|^__evalscope_",
                k,
                re.I,
            )
        }
    if isinstance(v, list):
        return [scrub(x) for x in v]
    if isinstance(v, str) and not v.startswith("data:image/"):
        v = re.sub(r"(?<!\d)(?:1[3-9]\d{9}|\d{17}[\dXx])(?!\d)", "[号码]", v)
        v = re.sub(r"[\w.+-]+@[\w.-]+\.[\w.-]+", "[邮箱]", v)
        return re.sub(r"(?i)bearer\s+\S+|sk-[A-Za-z0-9_-]{12,}", "[密钥]", v)
    return v


def load_trace(cfg):
    records = []
    for i, rec in enumerate(jsonl(cfg.performance.trace)):
        if not isinstance(rec, dict) or "timestamp" not in rec:
            raise ValueError(f"回放记录 {i + 1} 缺少 timestamp")
        ts = rec["timestamp"]
        if isinstance(ts, str):
            try:
                ts = float(ts)
            except ValueError:
                ts = datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
        if type(ts) not in (int, float) or not math.isfinite(ts):
            raise ValueError("无效时间戳")
        raw = rec.get("body", rec)
        if isinstance(raw, str):
            raw = json.loads(raw)
        if not isinstance(raw, dict):
            raise ValueError(f"回放记录 {i + 1} 的 body 应为对象")
        allowed = {
            "messages",
            "stream",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "top_p",
            "top_k",
            "tools",
            "tool_choice",
            "response_format",
            "chat_template_kwargs",
            "seed",
            "stop",
            "reasoning_effort",
            "presence_penalty",
            "repetition_penalty",
            "frequency_penalty",
            "parallel_tool_calls",
        }
        body = scrub({k: v for k, v in raw.items() if k in allowed})
        if not isinstance(body.get("messages"), list) or not body["messages"]:
            raise ValueError(f"回放记录 {i + 1} 缺少消息")
        for msg in body["messages"]:
            if not isinstance(msg, dict) or not msg.get("role"):
                raise ValueError(f"回放记录 {i + 1} 的消息无角色")
            blocks = msg.get("content")
            if isinstance(blocks, list):
                for block in blocks:
                    if not isinstance(block, dict) or block.get("type") not in ("image_url", "text"):
                        raise ValueError(f"回放记录 {i + 1} 只支持文字及本地图片")
                    if block["type"] == "image_url":
                        spec = block.get("image_url")
                        if not isinstance(spec, dict) or not str(spec.get("url", "")).startswith(
                            "data:image/"
                        ):
                            raise ValueError(f"回放记录 {i + 1} 图片须为本地 data URL")
        body["model"] = cfg.target.model
        body.setdefault("stream", cfg.generation.stream)
        if body["stream"] and "usage" in cfg.target.capabilities:
            body["stream_options"] = {"include_usage": True}
        if not ("max_tokens" in body or "max_completion_tokens" in body):
            body["max_tokens"] = cfg.shape("normal_chat").output_tokens
        name = rec.get("scenario", "normal_chat")
        if not isinstance(name, str) or not re.fullmatch(r"[\w-]+", name):
            raise ValueError("无效回放场景名")
        records.append((ts, name, body))
    if not records:
        raise ValueError("回放文件为空")
    records.sort(key=lambda x: x[0])
    return [((ts - records[0][0]) / cfg.performance.trace_speed, name, b) for ts, name, b in records]
