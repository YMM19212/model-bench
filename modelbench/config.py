"""Validated experiment descriptions. All durations use seconds unless suffixed _ms."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)

from .family import PROFILES, infer


class Section(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, hide_input_in_errors=True, protected_namespaces=()
    )


class Target(Section):
    api: Literal["openai"] = "openai"
    base_url: str
    model: str = Field(min_length=1)
    model_profile: Literal["openai", "qwen2", "qwen3", "qwen3-instruct", "qwen3-thinking", "qwen4"] = (
        "openai"
    )
    api_key_env: str | None = None
    hardware_url: str | None = None
    metrics_url: str | None = None
    tokenizer_path: Path | None = None
    trust_local_tokenizer: bool = False
    device_count: PositiveInt | None = None
    max_model_len: PositiveInt = 32768
    timeout: PositiveFloat = 120
    exclusive: bool = False
    capabilities: set[str] = {"streaming", "usage", "parameters", "multi_turn"}
    deployment: dict[str, str | int | float | bool] = {}

    @model_validator(mode="before")
    @classmethod
    def detect(cls, data):
        if isinstance(data, dict) and isinstance(data.get("model"), str) and "model_profile" not in data:
            return {**data, "model_profile": infer(data["model"]) or "openai"}
        return data

    @field_validator("base_url", "metrics_url", "hardware_url")
    @classmethod
    def clean_url(cls, value):
        if value is not None:
            u = urlsplit(value)
            if (
                u.scheme not in ("http", "https")
                or not u.hostname
                or u.username
                or u.password
                or u.query
                or u.fragment
            ):
                raise ValueError("使用不含凭据、查询参数或片段的 HTTP(S) 地址")
            return value.rstrip("/")
        return value

    def key(self):
        if self.api_key_env and not os.getenv(self.api_key_env):
            raise ValueError(f"未设置环境变量 {self.api_key_env}")
        return os.getenv(self.api_key_env) if self.api_key_env else None

    @property
    def url(self):
        return self.base_url + "/chat/completions"


class Generation(Section):
    stream: bool = True
    reasoning_effort: list[str] = Field(default=["default"], min_length=1)
    preserve_thinking: bool = True
    temperature: float | None = Field(default=None, ge=0, le=2)
    seed: int = 42
    send_seed: bool = False

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def yaml_off(cls, values):
        return (
            ["off" if v is False else "on" if v is True else v for v in values]
            if isinstance(values, list)
            else values
        )


class Closed(Section):
    start: PositiveInt = 1
    max_concurrency: PositiveInt = 128
    growth_factor: float = Field(default=2, gt=1)
    levels: list[PositiveInt] = []


class Open(Section):
    traffic: Literal["steady", "ramp", "step", "burst", "spike", "recovery"] = "steady"
    arrival: Literal["poisson", "fixed"] = "poisson"
    auto_rate: bool = True
    rates: list[PositiveFloat] = []
    max_rate: PositiveFloat = 100
    max_inflight: PositiveInt = 256
    max_lag_ms: PositiveFloat = 100
    rate_tolerance: float = Field(default=0.10, gt=0, lt=1)


class Warmup(Section):
    enabled: bool = True
    adaptive: bool = True
    min_requests: PositiveInt = 10
    max_seconds: PositiveFloat = 180
    exclude_overlap: bool = True
    window: PositiveFloat = 15
    min_completed: PositiveInt = 10
    throughput_cv: PositiveFloat = 0.1
    ttft_cv: PositiveFloat = 0.15


class Shape(Section):
    input_tokens: PositiveInt
    output_tokens: PositiveInt


SHAPES = {
    "short_chat": (1024, 256),
    "normal_chat": (4096, 512),
    "rag": (8192, 512),
    "long_document": (32768, 512),
    "long_output": (1024, 2048),
    "thinking": (4096, 4096),
    "multi_turn": (1024, 512),
    "vision": (1024, 512),
    "128k": (131072, 512),
    "256k": (262144, 512),
}


class Performance(Section):
    modes: list[Literal["closed", "open"]] = Field(default=["closed", "open"], min_length=1)
    closed: Closed = Closed()
    open: Open = Open()
    warmup: Warmup = Warmup()
    workloads: list[str] = Field(default=["short_chat", "rag", "mixed"], min_length=1)
    shapes: dict[str, Shape] = {}
    mix: dict[str, PositiveFloat] = {
        "short_chat": 0.50,
        "rag": 0.25,
        "long_document": 0.15,
        "long_output": 0.10,
    }
    cache_profiles: list[Literal["low_reuse", "shared_prefix"]] = Field(default=["low_reuse"], min_length=1)
    data_mode: Literal["natural", "fixed"] = "natural"
    corpus: Path | None = None
    trace: Path | None = None
    trace_speed: PositiveFloat = 1
    sample_interval: PositiveFloat = 1
    recovery_timeout: PositiveFloat = 60
    max_requests: PositiveInt = 50000
    max_point_seconds: PositiveFloat = 900
    turns: PositiveInt = 3
    soak: bool = False
    exact_requests: PositiveInt | None = None
    prefix_ratio: float = Field(default=0.8, gt=0, lt=1)
    progress_interval: float = Field(default=10, ge=0)
    scan_repetitions: PositiveInt = 1

    @model_validator(mode="after")
    def validate_matrix(self):
        if self.closed.start > self.closed.max_concurrency or any(
            v > self.closed.max_concurrency for v in self.closed.levels
        ):
            raise ValueError("并发超过 max_concurrency")
        if any(v > self.open.max_rate for v in self.open.rates) or (
            not self.open.auto_rate and not self.open.rates
        ):
            raise ValueError("请配置合法的开环 rates 和 max_rate")
        if (
            set(self.workloads) - set(self.shapes) - set(SHAPES) - {"mixed", "near_limit"}
            or not self.mix
            or set(self.mix) - set(self.shapes) - set(SHAPES)
        ):
            raise ValueError("场景未定义或混合场景为空")
        if (
            self.warmup.enabled
            and self.warmup.adaptive
            and self.warmup.window * 3 > self.warmup.max_seconds
        ):
            raise ValueError("预热时间应至少包含三个窗口")
        return self


class Optimization(Section):
    objective: Literal["goodput"] = "goodput"
    target_ratio: float = Field(default=0.95, gt=0, le=1)
    repetitions: PositiveInt = 3
    quick_repetitions: PositiveInt | None = None

    quality_check: bool = True
    business_probes: bool = False
    max_quality_drop_pp: float = Field(default=2, ge=0, le=100)
    quality_per_class: PositiveInt = 300
    quality_floor: float = Field(default=0.8, ge=0, le=1)
    max_refinements: int = Field(default=12, ge=0)
    error_window: PositiveFloat = 10
    stop_error_fraction: float = Field(default=0.05, ge=0, lt=1)

    def rounds(self, profile):
        if profile == "full":
            return max(3, self.repetitions)
        return self.quick_repetitions or min(2, self.repetitions)


class Budget(Section):
    duration: PositiveFloat = 30
    min_requests: PositiveInt = 20
    sustain: PositiveFloat = 180
    eval_limit: PositiveInt | None = 20


class Limit(Section):
    p95_ttft_ms: PositiveFloat | None = None
    p95_tpot_ms: PositiveFloat | None = None
    p95_e2e_ms: PositiveFloat
    p95_visible_ms: PositiveFloat | None = None


LIMITS = {
    "short_chat": (2, 50, 20),
    "normal_chat": (3, 60, 40),
    "rag": (4, 60, 40),
    "long_document": (10, 80, 60),
    "long_output": (3, 60, 130),
    "thinking": (5, 80, 360),
    "multi_turn": (4, 60, 45),
    "vision": (6, 80, 60),
    "128k": (35, 100, 100),
    "256k": (70, 100, 150),
    "near_limit": (150, 120, 240),
}


class SLO(Section):
    preset: Literal["interactive"] = "interactive"
    success_rate: float = Field(default=0.99, gt=0, le=1)
    joint_rate: float | None = Field(default=None, gt=0, le=1)
    limits: dict[str, Limit] = {}

    @model_validator(mode="before")
    @classmethod
    def collect(cls, data):
        data = dict(data)
        limits = dict(data.pop("limits", {}))
        for key in list(data):
            if key not in ("preset", "success_rate", "joint_rate"):
                limits[key] = data.pop(key)
        return {**data, "limits": limits}

    def limit(self, name):
        if name in self.limits:
            return self.limits[name]
        a, b, c = LIMITS.get(name, LIMITS["normal_chat"])
        return Limit(p95_ttft_ms=a * 1000, p95_tpot_ms=b, p95_e2e_ms=c * 1000)


class Functional(Section):
    suites: list[
        Literal[
            "protocol",
            "streaming",
            "parameters",
            "thinking",
            "tool_call",
            "structured_output",
            "token_usage",
            "long_context",
            "vision",
            "isolation",
            "multi_turn",
        ]
    ] = [
        "protocol",
        "streaming",
        "parameters",
        "thinking",
        "tool_call",
        "structured_output",
        "token_usage",
        "long_context",
        "vision",
        "isolation",
        "multi_turn",
    ]


class Evaluation(Section):
    datasets: list[str] = ["business"]
    dataset_args: dict[str, dict] = {}
    thresholds: dict[str, float] = {}
    business_file: Path | None = None
    offline: bool = True
    max_tokens: PositiveInt = 1024
    concurrency: PositiveInt = 1


class Report(Section):
    language: Literal["zh-CN"] = "zh-CN"
    formats: list[Literal["html", "json", "csv"]] = ["html", "json", "csv"]


class Config(Section):
    name: str = Field(default="modelbench", pattern=r"^[\w.-]+$")
    target: Target
    generation: Generation = Generation()
    performance: Performance = Performance()
    optimization: Optimization = Optimization()
    slo: SLO = SLO()
    functional: Functional = Functional()
    evaluation: Evaluation = Evaluation()
    report: Report = Report()
    quick: Budget = Budget()
    full: Budget = Budget(duration=180, min_requests=200, sustain=1800, eval_limit=None)

    @field_validator("full", mode="before")
    @classmethod
    def inherit_full(cls, value):
        if isinstance(value, dict):
            return {**cls.model_fields["full"].default.model_dump(), **value}
        return value

    @model_validator(mode="after")
    def validate_settings(self):
        def reject_embedded_secrets(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if re.search(
                        r"(?i)password|authorization|access[_-]?token|api[_-]?key|secret|cookie|^token$|headers",
                        k,
                    ):
                        raise ValueError(
                            "配置中禁止嵌入密钥或请求头，请通过 target.api_key_env 指定环境变量名"
                        )
                    reject_embedded_secrets(v)
            elif isinstance(obj, list):
                for val in obj:
                    reject_embedded_secrets(val)

        reject_embedded_secrets([self.target.deployment, self.evaluation.dataset_args])
        if self.target.api_key_env and not re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*", self.target.api_key_env):
            raise ValueError("api_key_env 必须是环境变量名")
        if any(not k.replace("_", "").isalnum() for k in self.evaluation.datasets):
            raise ValueError("无效评测集名称")
        if set(self.performance.mix) & {"mixed", "multi_turn", "near_limit"}:
            raise ValueError("混合负载仅支持独立单轮场景")
        if set(self.performance.shapes) & {"mixed", "near_limit", "replay"}:
            raise ValueError("不能覆盖特殊场景")
        if set(self.slo.limits) - set(LIMITS) - set(self.performance.shapes) and not self.performance.trace:
            raise ValueError("未知 SLO 场景，请检查场景名")
        allowed = PROFILES.get(self.target.model_profile)
        if allowed and set(self.generation.reasoning_effort) - set(allowed):
            raise ValueError(f"{self.target.model_profile} 思考参数只允许 {'/'.join(allowed)}")
        if any(v < 0 or v > 1 for v in self.evaluation.thresholds.values()):
            raise ValueError("评测通过阈值应在 0~1 之间")
        if self.performance.data_mode == "fixed" and "ignore_eos" not in self.target.capabilities:
            raise ValueError("定长模式要求服务声明支持 ignore_eos")
        if any(not v.replace("_", "").isalnum() for v in self.generation.reasoning_effort):
            raise ValueError("无效的思考强度")
        if any(not k.replace("_", "").isalnum() for k in self.performance.shapes):
            raise ValueError("无效的场景名")
        return self

    def shape(self, name):
        if name in self.performance.shapes:
            return self.performance.shapes[name]
        i, o = (self.target.max_model_len - 576, 512) if name == "near_limit" else SHAPES[name]
        return Shape(input_tokens=i, output_tokens=o)


def load_config(path):
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return config_from_data(data, path.parent)


def config_from_data(data, base):
    cfg = Config.model_validate(data)
    for section, keys in [
        (cfg.target, ["tokenizer_path"]),
        (cfg.performance, ["corpus", "trace"]),
        (cfg.evaluation, ["business_file"]),
    ]:
        for key in keys:
            v = getattr(section, key)
            if v is not None:
                setattr(section, key, (base / Path(os.path.expandvars(str(v))).expanduser()).resolve())
    for opts in cfg.evaluation.dataset_args.values():
        for key in ("dataset_id", "local_path"):
            if key in opts and (cfg.evaluation.offline or str(opts[key]).startswith((".", "/", "~", "$"))):
                opts[key] = str((base / Path(os.path.expandvars(opts[key])).expanduser()).resolve())
        if "local_path" in opts:
            if "dataset_id" in opts:
                raise ValueError("本地评测路径只需设置 dataset_id")
            opts["dataset_id"] = opts.pop("local_path")
    return cfg
