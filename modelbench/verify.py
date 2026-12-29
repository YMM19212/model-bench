"""Contract tests send raw HTTP. Unsupported, failed and unavailable are separate outcomes."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

import httpx
import jsonschema

from .monitor import hardware, scrape
from .protocol import ProtocolError, client, request, require
from .util import dump
from .workloads import cjk_font, count_prompt, get_tokenizer, picture, settings, user

PARAMS = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1, "maximum": 7}},
    "required": ["city", "days"],
    "additionalProperties": False,
}
TOOL = {
    "type": "function",
    "function": {"name": "weather", "description": "查询指定城市未来几天的天气", "parameters": PARAMS},
}
SCHEMA = {
    "type": "object",
    "properties": {
        "order": {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
            "additionalProperties": False,
        }
    },
    "required": ["order"],
    "additionalProperties": False,
}


def check(cfg):
    t = cfg.target
    result = dict(
        model=t.model,
        base_url=t.base_url,
        profile=t.model_profile,
        evalscope=version("evalscope"),
        device_count=t.device_count,
        declared_deployment=t.deployment,
        max_model_len=t.max_model_len,
    )
    with client(cfg) as http:
        try:
            r = http.get(t.base_url + "/models", timeout=6)
            if r.status_code == 200:
                models = r.json()["data"]
                result["models"] = [m["id"] for m in models]
                match = next((m for m in models if m["id"] == t.model), None)
                if not match:
                    raise ValueError(f"服务未列出配置的模型 {t.model}")
                result["reported_context"] = match.get("max_model_len")
                if match.get("max_model_len") and t.max_model_len > match["max_model_len"]:
                    raise ValueError("配置的上下文超过服务声明上限")
            else:
                result["models_http"] = r.status_code
        except httpx.HTTPError as ex:
            result["models_error"] = type(ex).__name__
        tk = get_tokenizer(cfg)
        trials = {}
        for effort in cfg.generation.reasoning_effort:
            body = {
                **settings(cfg, effort),
                "messages": [user("只回答数字3")],
                "max_tokens": min(1024, max(1, t.max_model_len - 64)),
            }
            reply = request(http, cfg, body)
            trial = dict(
                first_request_ms=(reply.end - reply.start) * 1000,
                chat_http=reply.code,
                chat_ok=not reply.error,
                chat_error=reply.error,
                usage=reply.valid_usage(),
            )
            if tk and reply.valid_usage():
                trial["prompt_tokens_local"] = count_prompt(tk, body)
                trial["prompt_tokens_server"] = reply.usage.get("prompt_tokens")
                trial["tokenizer_match"] = trial["prompt_tokens_local"] == trial["prompt_tokens_server"]
            trials[effort] = trial
        result.update(next(iter(trials.values())))
        result["efforts"] = trials
        for effort, trial in trials.items():
            if trial.get("tokenizer_match") is False:
                result["tokenizer_match"] = False
            if not trial["chat_ok"]:
                result.update(chat_ok=False, chat_error=f"{effort} {trial['chat_error']}")
    with httpx.Client(trust_env=False) as http:
        result["metrics_available"] = sorted(scrape(http, cfg))
        result["hardware_observed"] = hardware(http, cfg)
    return result


def assert_tool(reply, city="上海", days=2):
    require(len(reply.calls) == 1, "工具调用次数错误")
    call = next(iter(reply.calls.values()))
    require(call["id"] and call["function"]["name"] == "weather", "工具名或 ID 错误")
    args = json.loads(call["function"]["arguments"])
    jsonschema.validate(args, PARAMS)
    require(args == {"city": city, "days": days}, "工具参数值错误")
    return call


def verify(cfg, path, quick=True):
    caps = cfg.target.capabilities
    rows = []
    default = (
        "off" if cfg.target.model_profile in ("qwen4", "qwen3") else cfg.generation.reasoning_effort[0]
    )
    http = client(cfg)

    def run(group, name, fn, cap=None):
        if group not in cfg.functional.suites:
            return
        start = time.perf_counter()
        status = "PASS"
        note = ""
        if cap and cap not in caps:
            status, note = "SKIP", "未声明 " + cap
        elif name == "图文 ocr" and not cjk_font():
            status, note = "SKIP", "缺少中文字体，请设置 MODELBENCH_CJK_FONT"
        elif name.startswith("流式") and "streaming" not in caps:
            status, note = "SKIP", "未声明 streaming"
        else:
            try:
                note = fn() or ""
            except ProtocolError as e:
                status, note = "FAIL", str(e)
            except (jsonschema.ValidationError, json.JSONDecodeError, KeyError, TypeError) as e:
                status, note = "FAIL", type(e).__name__
            except Exception as e:
                status, note = "ERROR", type(e).__name__
        rows.append(
            dict(
                group=group,
                name=name,
                status=status,
                note=note,
                ms=round(1000 * (time.perf_counter() - start), 1),
            )
        )
        dump(path, rows)

    def send(text="只回答数字7", stream=False, effort=default, history=None, **kwargs):
        body = {
            **settings(cfg, effort, stream),
            "messages": history or [user(text)],
            "max_tokens": 128,
            **kwargs,
        }
        r = request(http, cfg, body)
        if r.code in (0, 429) or r.code >= 500 or r.error == "timeout":
            raise RuntimeError(r.error)
        require(not r.error, r.error or "无效响应")
        require(r.identifier and r.role == "assistant", "缺少请求 ID 或角色")
        return r

    def plain(stream):
        r = send("只原样输出文本「春天 & SQL-17」，不含引号。", stream)
        require("春天" in r.text and "SQL-17" in r.text and r.finish == "stop", "输出或终止原因异常")
        if stream:
            require(r.events > 1 and r.visible is not None, "流式分片不完整")

    def reject(**patch):
        body = {**settings(cfg, default, False), "messages": [user("你好")], "max_tokens": 10, **patch}
        r = request(http, cfg, body)
        if r.code in (0, 429) or r.code >= 500:
            raise RuntimeError("传输或限流")
        require(r.code in (400, 422), f"预期参数拒绝，收到 HTTP {r.code}")
        return f"HTTP {r.code}"

    def usage(stream):
        prompt = "只回答数字7"
        r = send(prompt, stream)
        require(r.valid_usage(), "usage 数量关系错误")
        tk = get_tokenizer(cfg)
        if tk:
            n = count_prompt(tk, {**settings(cfg, default, stream), "messages": [user(prompt)]})
            require(n == r.usage["prompt_tokens"], f"本地 {n}，服务 {r.usage['prompt_tokens']}")
        return f"输入 {r.usage['prompt_tokens']}，输出 {r.usage['completion_tokens']}"

    def history():
        r = send(
            history=[
                {"role": "system", "content": "只返回答案，不解释。"},
                user("请记住代号 MZ918"),
                {"role": "assistant", "content": "已记住。"},
                user("代号是什么？"),
            ]
        )
        require("MZ918" in r.text, "未正确引用前文")

    def params():
        r = send("请从一写到一百，逐项详细列出。", temperature=0, top_p=0.9, seed=12, max_tokens=5)
        require(r.finish == "length" and r.usage.get("completion_tokens", 5) <= 5, "max_tokens 未限长")
        r = send("请严格复制 ABCENDXYZ", temperature=0, stop=["END"])
        require("ABC" in r.text and "END" not in r.text and "XYZ" not in r.text, "stop 未生效")

    def tool(stream, choice):
        tools = [
            TOOL,
            {
                "type": "function",
                "function": {
                    "name": "add",
                    "description": "加法",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}},
                        "required": ["x"],
                    },
                },
            },
        ]
        force = {"type": "function", "function": {"name": "weather"}} if choice == "named" else choice
        prompt = (
            "请使用天气工具查询上海未来2天的天气。"
            if choice != "none"
            else "无需查询天气，请直接回复：暂不查询。"
        )
        r = send(prompt, stream, tools=tools, tool_choice=force, temperature=0)
        if choice == "none":
            require(not r.calls, "禁止模式仍调用了工具")
            return
        call = assert_tool(r)
        run(
            "tool_call",
            ("流式" if stream else "非流式") + " " + choice + " 结束标志",
            lambda: require(r.finish == "tool_calls", f"有调用但 finish_reason={r.finish}"),
        )
        if choice == "named":
            follow = send(
                stream=stream,
                history=[
                    user(prompt),
                    r.message(),
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": '{"forecast":"晴天，最高温度29摄氏度"}',
                    },
                ],
                tools=tools,
                tool_choice="none",
            )
            require("29" in follow.text, "未引用模拟工具返回值")

    def parallel_tools(stream):
        r = send(
            "并行查询上海未来2天和杭州未来3天的天气，每个城市单独调用一次。",
            stream,
            tools=[TOOL],
            tool_choice="required",
            parallel_tool_calls=True,
            temperature=0,
            max_tokens=512,
        )
        require(len(r.calls) == 2 and r.finish == "tool_calls", "需要两个独立工具调用")
        values = set()
        ids = set()
        for call in r.calls.values():
            require(call["id"] and call["function"]["name"] == "weather", "调用 ID 或工具名异常")
            ids.add(call["id"])
            args = json.loads(call["function"]["arguments"])
            jsonschema.validate(args, PARAMS)
            values.add((args["city"], args["days"]))
        require(len(ids) == 2 and values == {("上海", 2), ("杭州", 3)}, "并行调用串参或 ID 重复")

    def structured(stream, strict):
        fmt = (
            {"type": "json_schema", "json_schema": {"name": "ticket", "schema": SCHEMA, "strict": True}}
            if strict
            else {"type": "json_object"}
        )
        r = send("只返回 JSON 对象，order 里面的 id 为整数 42。", stream, response_format=fmt)
        obj = json.loads(r.text)
        jsonschema.validate(obj, SCHEMA)
        require(obj["order"]["id"] == 42, "字段值不正确")

    def thinking(effort, preserve):
        history = [
            user("请记下数字 12"),
            {"role": "assistant", "reasoning": "保留数字。", "content": "已记下。"},
            user("计算这个数的平方，只输出数字。"),
        ]
        kwargs = {}
        if cfg.target.model_profile == "qwen4":
            kwargs["chat_template_kwargs"] = {"reasoning_effort": effort, "preserve_thinking": preserve}
        r = send(stream=True, effort=effort, history=history, max_tokens=1024, **kwargs)
        require("144" in r.text and "<think>" not in r.text, "最终答案异常或思考内容泄漏")
        if effort == "off":
            require(not r.reasoning, "关闭后仍返回思考内容")
        elif effort in ("on", "low", "high", "xhigh") or cfg.target.model_profile == "qwen3-thinking":
            require(bool(r.reasoning), "未观测到独立思考内容，请检查模板和推理解析器")
        return f"思考字符 {len(r.reasoning)}，可见字符 {len(r.text)}"

    def vision(kind):
        if kind == "ocr":
            r = send(
                [picture("春江路口"), {"type": "text", "text": "按原文提取图片中的中文，只回答原文。"}]
            )
            require("春江路口" in r.text, f"期望 春江路口，识别为 {r.text[:32]}")
            return
        images = [picture("5831", table=kind == "table")]
        if kind == "multi":
            images.append(picture("2716"))
        question = (
            "表中 B 列数值是多少？" if kind == "table" else "按顺序识别图片上的四位数字，只输出数字。"
        )
        r = send([*images, {"type": "text", "text": question}])
        require(
            "5831" in r.text and (kind != "multi" or r.text.find("2716") > r.text.find("5831")),
            "图像识别或顺序错误",
        )

    def isolation():
        codes = ["T731", "J287", "P543", "W982"]
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(lambda code: send("仅输出本会话代号 " + code, True), codes))
        require(
            all(
                code in r.text and not any(other in r.text for other in codes if other != code)
                for r, code in zip(replies, codes)
            ),
            "并发会话内容串扰",
        )
        require(len({r.identifier for r in replies}) == len(codes), "返回 ID 重复")

    try:
        run("protocol", "中文与非流式结构", lambda: plain(False))
        run("streaming", "SSE 增量与结束帧", lambda: plain(True), "streaming")
        run("parameters", "参数与停止条件", params, "parameters")
        run("parameters", "非法输出长度", lambda: reject(max_tokens=-1), "parameters")
        run("parameters", "缺失消息", lambda: reject(messages=None), "parameters")
        run("multi_turn", "多轮记忆与系统指令", history, "multi_turn")
        run(
            "long_context",
            "输入输出联合超限",
            lambda: reject(max_tokens=cfg.target.max_model_len + 1),
            "strict_context",
        )
        run("isolation", "并发内容与请求 ID 隔离", isolation, "streaming")
        for stream in (False, True):
            mode = "流式" if stream else "非流式"
            run("token_usage", mode + " Token 计量", lambda: usage(stream), "usage")
            for strict in (False, True):
                run(
                    "structured_output",
                    mode + (" JSON Schema" if strict else " JSON"),
                    lambda: structured(stream, strict),
                    "structured_output",
                )
            if not quick and "parallel_tool_calls" in caps:
                run("tool_call", mode + " 并行工具参数隔离", lambda: parallel_tools(stream), "tool_call")
            for choice in ["named", "none"] if quick else ["auto", "none", "required", "named"]:
                run("tool_call", mode + " " + choice, lambda: tool(stream, choice), "tool_call")
        run(
            "tool_call",
            "缺失工具名",
            lambda: reject(tools=[{"type": "function", "function": {"parameters": PARAMS}}]),
            "tool_call",
        )
        efforts = ["off", "high"] if quick else ["off", "low", "high", "xhigh"]
        if cfg.target.model_profile != "qwen4":
            efforts = (
                ["off", "on"] if cfg.target.model_profile == "qwen3" else cfg.generation.reasoning_effort
            )
        for effort in efforts:
            run("thinking", "思考 " + effort, lambda: thinking(effort, True), "thinking")
        if cfg.target.model_profile == "qwen4":
            run("thinking", "关闭历史思考", lambda: thinking("high", False), "thinking")
        for kind in ["single"] if quick else ["single", "multi", "table", "ocr"]:
            run("vision", "图文 " + kind, lambda: vision(kind), "vision")
    finally:
        http.close()
    dump(path, rows)
    return rows
