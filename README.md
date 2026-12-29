# ModelBench · 大模型服务测试

用 Docker 测试已部署的 OpenAI 兼容服务，检查接口、回答质量和性能，生成中文离线报告。

## 一键部署与测试

**日常压测选 [Lite](#lite)，要跑 C-Eval、CMMLU 等标准题库选 [Full](#full)。** 两版的性能测量方法相同。

| 能力 | Lite | Full |
| :--- | :---: | :---: |
| 开闭环压测、预热、长稳 | ✓ | ✓ |
| 固定档位综合回归 | ✓ | ✓ |
| 流式、工具调用、思考、视觉 | ✓ | ✓ |
| 业务题、长文检索 | ✓ | ✓ |
| 离线报告、结果对比 | ✓ | ✓ |
| 内置选择题（EvalScope） | — | ✓ |
| 外部标准题库（自备数据） | — | ✓ |

在 Linux AMD64 或 ARM64 上，只需 Docker 和可访问的 `/v1/chat/completions` 接口。测试机无需 GPU、Python 或模型权重。

**任选一段，改两处即可运行。** `--url` 填服务地址，保留 `/v1`。`--model` 填模型 ID。首次运行自动从 [GHCR](https://github.com/YMM19212/model-bench/pkgs/container/model-bench) 匿名拉取匹配架构的镜像，随后向服务发送真实请求。

### Lite

检查协议、流式响应和 token 计数，每类业务题抽 1 道。随后用单并发测试短对话，测量至少 10 秒且至少发出 3 次请求。

```bash
mkdir -p "$HOME/model-bench/results" && \
docker run --rm --network host --user "$(id -u):$(id -g)" \
  -v "$HOME/model-bench/results:/results" \
  ghcr.io/ymm19212/model-bench:0.4.0-lite \
  run --preset smoke --url http://127.0.0.1:8000/v1 --model Qwen3-8B \
  --output-dir /results
```

### Full

在 Lite 短测基础上，额外用 EvalScope 评测 1 道内置选择题。两条首测命令都无需外部题库或分词器。

```bash
mkdir -p "$HOME/model-bench/results" && \
docker run --rm --network host --user "$(id -u):$(id -g)" \
  -v "$HOME/model-bench/results:/results" \
  ghcr.io/ymm19212/model-bench:0.4.0-full \
  run --preset smoke --url http://127.0.0.1:8000/v1 --model Qwen3-8B \
  --datasets business,general_mcq --output-dir /results
```

**打开报告**　按终端打印的运行目录名，在宿主机打开 `~/model-bench/results/<运行目录>/report.html`。先看失败和跳过的接口，再看答题得分和首字延迟。要跑约半小时的综合回归，将上方任一命令的 `--preset smoke` 换成 `--preset full`。Full 镜像还需去掉 `--datasets business,general_mcq`，以便自动选择题库。详见[选择方案](#选择方案)。

<details>
<summary>只下载镜像、指定 CPU 架构或在离线服务器安装</summary>

按需拉取其中一个版本。固定版本便于复测，滚动标签 `lite`、`full` 跟随新版本，`latest` 指向 Lite。

```bash
docker pull ghcr.io/ymm19212/model-bench:0.4.0-lite
docker pull ghcr.io/ymm19212/model-bench:0.4.0-full
```

为其他架构预下载时，在 `docker pull` 后加 `--platform linux/arm64` 或 `--platform linux/amd64`。已有离线安装包时，按[离线安装指南](packaging/README.md)校验并运行 `bash install.sh`。安装包会提供宿主机命令，单独拉取镜像只下载容器。

</details>

## 用镜像做日常测试

[连接服务](#连接服务) · [选择方案](#选择方案) · [验证接口与答案](#验证接口与答案) · [性能压测](#性能压测) · [查看与对比报告](#查看与对比报告) · [源码运行](#源码运行) · [构建镜像](#构建镜像)

### 连接服务

反复测试时，先在 Bash 里执行一次下面的函数，后面就能直接用 `model-bench`。使用 Full 时把第一行的 `lite` 改成 `full`。函数只在当前终端生效。已用[离线包](packaging/README.md)安装命令的用户可跳过这一步。

```bash
MB_IMAGE=ghcr.io/ymm19212/model-bench:0.4.0-lite
mkdir -p "$HOME/model-bench"/{configs,tokenizers,datasets,results}

model-bench() {
  docker run --rm --network host --user "$(id -u):$(id -g)" \
    -v "$HOME/model-bench:/bench" -w /bench \
    -e MODELBENCH_HOME=/bench \
    "$MB_IMAGE" "$@"
}
```

**保存一个 Qwen 服务。** 只需配置一次。`check` 会发请求。

```bash
model-bench target add q3 --url http://127.0.0.1:8000/v1 --model Qwen3-8B
model-bench target use q3
model-bench check
```

后续示例沿用当前目标。使用上面的函数时，宿主机 `~/model-bench/` 映射到容器 `/bench/`，命令中的 `datasets/`、`results/` 等相对路径从这里开始。只把测试所需的文件放进该目录。用 `model-bench --version` 确认版本，`model-bench --help` 查看全部命令。

<details>
<summary>其他 OpenAI 兼容服务、Qwen 别名和多服务切换</summary>

`target` 管理支持 Qwen 对话模板。其他兼容服务可以直接指定地址和模型，或根据 [openai.yaml](configs/openai.yaml) 准备 `~/model-bench/configs/chat.yaml`。

```bash
model-bench run --preset smoke --url http://127.0.0.1:8000/v1 --model demo-chat --model-profile openai
model-bench perf -c configs/chat.yaml --mode closed --concurrency 1,2 --dry-run
```

| Qwen 类型 | `--model-profile` | `--thinking` |
| --- | --- | --- |
| Qwen2 / 2.5 Instruct | `qwen2` | `default` |
| Qwen3 / 3.5 / 3.6 混合版 | `qwen3` | `default`、`off`、`on` |
| Qwen3 / Qwen3-VL Instruct | `qwen3-instruct` | `default` |
| Qwen3 / Qwen3-VL Thinking | `qwen3-thinking` | `default` |
| Qwen4 | `qwen4` | `default`、`off`、`low`、`high`、`xhigh` |

- 服务使用别名时，用 `--model-profile` 指定模板。上下文默认 32,768，使用 `--max-model-len` 填写实际部署值。混合版通过 `chat_template_kwargs.enable_thinking` 切换思考，固定版本不发送开关。
- `target list` 列出目标，`target inspect q3` 显示配置。`--target q3` 仅对本次命令生效，`target reset` 取消默认目标。更新同名目标时，`target add ... --replace` 会整体替换条目。
- `-c` 指定 YAML 后忽略当前目标。使用 `-c configs/chat.yaml --target q3` 可以沿用 YAML 的测试配置并换成 q3 的连接信息与默认思考档。显式命令行参数最后生效。更换模型或地址后要重新核对分词器和独占声明。
- 使用 `--capabilities` 会替换完整能力清单。按服务实际支持情况填写，例如 `streaming,usage,parameters,multi_turn,thinking,tool_call,structured_output,ignore_eos`。视觉与并行工具还需分别声明 `vision`、`parallel_tool_calls`。

</details>

### 选择方案

**日常回归用 `quick`，一次看完功能、质量和性能用 `full`。** Lite 和 Full 是镜像版本，决定能用哪些题库。`--preset` 选择本次测试的内容和时长。

从 0.3.0 升级时，请留意 `run` 现在只测固定档位。需要原来的寻优和带压复验时，单独使用 `tune --preset standard`。

| 方案 | 用途 | 默认性能档位 | 纯测量时间 |
| --- | --- | --- | ---: |
| `smoke` | 联调接口，检查基础能力 | 短对话，单并发 | 10 秒 |
| `quick` | 快速回归 | 3 个场景，各测 1、4 并发和 0.5 RPS | 4 分 30 秒 |
| `standard` | 观察混合流量 | 1 组混合请求，3 档并发、2 档 RPS | 7 分 30 秒 |
| **`full`** | **约半小时综合测试** | **3 个场景，各测 1、4、8 并发和 0.25、0.5 RPS** | **22 分 30 秒** |

保存目标后，先预览，再执行。只测性能时，将 `run` 换为 `perf`。

```bash
model-bench run --preset full --dry-run
model-bench run --preset full
```

**Full 怎么用这 30 分钟？** 默认 15 档，每档 90 秒，另外留出 7 分 30 秒给预检、接口、答题、预热、补样和排空。总时限从服务预检开始计算，报告生成另计。达到时限会保留已完成的测量，返回 `124`，可用原命令加 `--resume results/原运行目录` 继续。慢模型或扩大矩阵时可用 `--max-time 45m` 调整。提前完成就结束。

<details>
<summary>Full 的测试内容、样本量和取舍</summary>

- **功能**　启用全部功能组，按服务声明检查流式、多轮、参数、工具、结构化输出、思考、视觉等。未声明的可选能力单列跳过。
- **答题**　默认使用内置业务样题，有本地分词器且上下文足够时加中文长文检索，Full 镜像和源码版再加选择题。业务题每类最多 6 道，EvalScope 题库传入 `limit=6`，检索按可用长度各测 5 个深度。可用 `--datasets` 指定题库。完整题库另用 `eval --profile full`。
- **性能**　短对话 1024/256、普通对话 4096/512、RAG 8192/512，分别为目标输入和最大生成 token 数。按上下文过滤，默认自然结束、低前缀复用、一个思考档。没有分词器时输入按字符近似，比较前核对实际 token 分布。
- **预热和测量**　每个场景分模式预热，闭环每档再预热两倍并发数，开环按固定间隔预热 2 次。预热和过渡请求不计入测量。每档至少 8 次测量请求，未满时补样至最长 105 秒。低样本量下请谨慎解读 P95。
- **结果**　逐档查看成功率、Goodput、首字延迟和生成速度。Full 任一档无效或未达标会返回 `1`。本方案不推算最大容量，不搜索推荐负载，也不做持续复验。长稳、共享前缀、多思考档和超长上下文可按需单测。

</details>

`--dry-run` 不访问服务。先看 `estimate`、`limits`、`errors` 和 `warnings`。`doctor --local` 会加载本地分词器，`doctor` 还会访问服务。单独指定 `--profile full` 沿用 YAML 的完整预算，**只有 `--preset full` 默认设定 30 分钟时限**。

### 验证接口与答案

只关心一项能力时可以跳过压测。`verify` 检查接口行为，`eval` 用标准答案评分。

```bash
model-bench verify --suite protocol,streaming,token_usage
model-bench eval --datasets business
```

<details>
<summary>工具调用、结构化输出、思考和视觉</summary>

```bash
model-bench list suites
model-bench verify --suite tool_call,structured_output --profile full
model-bench verify --suite thinking,vision --profile full
```

先在目标中声明待测能力。未声明、缺少资源的项目会显示 `SKIP`，显式指定的功能组有跳过项时会返回非零。工具用例校验参数拼接、结束原因和模拟结果回填，不执行模型提出的外部操作。完整用例还覆盖多图、表格和中文 OCR。中文 OCR 需可用字体，可在 Docker 函数的镜像名前加 `-e MODELBENCH_CJK_FONT=/bench/fonts/NotoSansCJK-Regular.ttc` 并放好对应文件。

</details>

<details>
<summary>用自己的业务题评分</summary>

把题目保存到 `~/model-bench/datasets/business.jsonl`，每行一个 JSON 对象。下面是一道工单分类题。

```json
{"id":"ticket-001","category":"工单分类","prompt":"在排水和公交中选择类别，只返回类别名。公交车到站不停。","expected":"公交"}
```

```bash
model-bench eval --dataset datasets/business.jsonl --profile full --min-score 0.9
```

默认快速档每类最多 20 题，`--profile full` 默认不限题量。`--min-score 0.9` 要求每个评分项至少 90%，也可在 YAML 的 `evaluation.thresholds` 为各数据集设置分数线。未设置时只评分。文本去掉首尾空白后精确匹配，JSON 对象要求原始答案可直接解析且内容相同。字段准确率和 F1 另行剥离 Markdown 围栏后计算。

</details>

<details>
<summary>Full 镜像运行 EvalScope 标准题库</summary>

先用随镜像提供的 [6 道选择题](modelbench/assets/mcq/service_val.jsonl) 验证评分流程。以下第一行用于切换上面的 Bash 函数。

```bash
MB_IMAGE=ghcr.io/ymm19212/model-bench:0.4.0-full
model-bench eval --datasets general_mcq
```

外部题库默认离线读取。以 C-Eval 为例，把快照放入 `~/model-bench/datasets/ceval/`，在 `~/model-bench/configs/ceval.yaml` 写入以下配置。YAML 中的相对路径从配置文件所在目录算起。

```yaml
target:
  base_url: http://127.0.0.1:8000/v1
  model: Qwen3-8B
evaluation:
  offline: true
  datasets: [ceval]
  dataset_args:
    ceval:
      dataset_id: ../datasets/ceval
```

```bash
model-bench doctor --local -c configs/ceval.yaml --target q3
model-bench eval -c configs/ceval.yaml --target q3 --profile full
```

`list datasets` 列出常用名称，实际可用范围取决于本地数据和依赖。标准题库由 EvalScope 1.16.0 执行，题目格式、子集和评分规则见官方 [LLM 评测集](https://evalscope.readthedocs.io/zh-cn/latest/get_started/supported_dataset/llm.html)、[VLM 评测集](https://evalscope.readthedocs.io/zh-cn/latest/get_started/supported_dataset/vlm.html) 和 [评测参数](https://evalscope.readthedocs.io/zh-cn/latest/get_started/parameters.html)。上游文档跟随最新版，ModelBench 支持的命令行选项以 `model-bench eval -h` 为准。

</details>

### 性能压测

`perf` 只测指定档位。先选你关心的问题，预览后去掉 `--dry-run` 执行。

| 问题 | 模式 | 命令 |
| --- | --- | --- |
| 并发多高时延迟开始上升？ | 闭环，完成一个补一个 | `model-bench perf --mode closed --concurrency 1,2,4,8 --dry-run` |
| 请求持续到来时，服务会不会排队？ | 开环，按每秒请求数（RPS）到达 | `model-bench perf --mode open --rate 1,2,4 --arrival poisson --dry-run` |
| 连续运行会不会变慢？ | 单一负载长稳测试 | `model-bench soak --concurrency 2 --duration 8h --dry-run` |

**按模型名自动选择分词器。** 测试机上已有模型目录时，给上面的 Docker 函数增加一行挂载即可。在镜像名之前加入 `-v /path/to/models:/bench/tokenizers:ro`，把宿主机路径换成自己的模型库。模型名是 `Qwen3-8B` 时，工具直接使用其中的 `Qwen3-8B/`，无需复制权重或逐次传 `--tokenizer`。远程发压时只需在 `~/model-bench/tokenizers/Qwen3-8B/` 放好匹配的分词器、配置和聊天模板。

先用 `check` 核对本地计数与服务端的 `usage`，再测试指定长度。

```bash
model-bench check
model-bench --input 4096 --output 512
```

省略子命令相当于 `perf`。上例按单并发测量，输入 4,096 个 token（含模板），最多生成 512 个。指定结果目录用 `--output-dir`。必须固定输出长度时，加 `--fixed-output`，服务需支持 `min_tokens` 和 `ignore_eos`，目标的能力清单也需声明 `ignore_eos`。未指定长度且没有分词器时，工具按字符近似构造输入，以服务返回的用量为准。

<details>
<summary>分词器匹配规则与手动覆盖</summary>

- 默认按 Qwen 模型名最后一段查找同名目录。服务别名与目录名不同时，用 `--tokenizer tokenizers/实际目录`。显式路径优先。
- 还支持 `组织/模型名` 子目录、忽略大小写、连字符与下划线互换，以及唯一匹配的 Hugging Face 缓存快照。源码用户可设置 `export MODELBENCH_TOKENIZER_ROOT=/path/to/models`，在默认分词器库之后查找该目录。
- 不按 Qwen 大版本猜测词表，不联网下载，不自动信任自定义代码。遇到多个候选时用 `--tokenizer` 明确指定。用 `model-bench perf --dry-run` 查看实际选中的 `tokenizer` 路径。

</details>

<details>
<summary>时长、请求数、预热和延迟阈值</summary>

```bash
model-bench perf --mode both --concurrency 1,2,4 --rate 1,2 \
  --duration 2m --min-requests 30 --repeat 3 --warmup auto \
  --ttft 2000 --tpot 50 --success-rate 0.99 --joint-rate 0.95 --dry-run
```

| 参数 | 含义 |
| --- | --- |
| `--duration`、`--min-requests` | 单档同时满足时长和最低请求数才结束。按数量扫描可改用 `--requests 500`，不与前两项混用 |
| `--warmup auto` / `10` / `off` | 等待稳态 / 指定最低预热量 / 关闭预热。预热请求不计入测量 |
| `--repeat` | `perf` 的每档扫描轮数，或寻优时的关键档总轮数 |
| `--ttft`、`--tpot`、`--e2e` | P95 首字、每个输出 token 和端到端的延迟上限，单位毫秒。前两项要求流式响应 |
| `--success-rate`、`--joint-rate` | 请求成功率下限、同时满足所有适用延迟要求的请求比例下限 |
| `--max-inflight`、`--max-requests` | 开环在途上限、单档请求上限（含预热）。到达保护边界可能停发 |
| `--max-point-time`、`--max-time` | 单档补样时限、本次执行总时限。确认预估时间后再安排长测 |

</details>

<details>
<summary>输入和生成专项、前缀缓存、流量回放与监控</summary>

```bash
model-bench perf --preset prefill --dry-run
model-bench perf --input 1024,4096 --output 128,512 \
  --cache-mode low_reuse,shared_prefix --prefix-ratio 0.8 --seed 42 --dry-run
model-bench perf --traffic recovery --rate 4 --duration 3m --warmup 5 --dry-run
```

- **输入与生成**　`prefill` 测 1K、4K、8K、16K 输入和 1 个输出 token。声明 `ignore_eos` 后可用 `model-bench perf --preset decode --dry-run` 预览 128 输入与 256、512、1024、2048 定长输出。自定义多档长度时会测试所有输入和输出组合。
- **缓存**　`low_reuse` 在前部改变文本，`shared_prefix` 在后部改变文本。比例只控制输入构造，真实命中需看服务端指标。`--corpus` 可指定 UTF-8 文本。固定种子便于复测，服务残留缓存仍可能影响结果。
- **超长上下文**　有匹配分词器时，`model-bench perf --suite long-context --mode closed --concurrency 1 --dry-run` 按实际上下文上限筛选 128K、256K 和接近上限的长度。要同时做检索，改用 `run` 并指定负载。专项最多 4 并发、8 在途。
- **流量变化**　`--traffic` 支持 `ramp`、`step`、`burst`、`spike`、`recovery`，`--rate` 为峰值。恢复测试按 25%、100%、25% 分段到达，不参与容量选点。
- **回放**　先将脱敏后的 [trace.jsonl](configs/trace.jsonl) 放入 `datasets/`，执行 `model-bench perf --mode open --trace datasets/trace.jsonl --trace-speed 1 --dry-run`。每行含 `timestamp`、`scenario`、`body`，时间戳可用秒或带时区的 ISO 时间。`--trace-speed 2` 将间隔减半。回放不另加预热。Qwen4 可参考[关闭思考的轨迹](configs/trace-qwen4.jsonl)。
- **监控**　`--metrics-url` 指向 vLLM 的 Prometheus 指标，`--hardware-url` 指向专属节点的 DCGM 指标。设备值取该地址暴露的所有设备中的最大值。客户端采样见 `client.json`。

</details>

<details>
<summary>可选的容量专项 · 仅在独占窗口使用 tune</summary>

日常 `run` 和 `perf` 不执行寻优。旧的混合流量寻优保留在独立命令中，使用前确认分词器匹配并取得独占窗口。此专项没有半小时时限。

```bash
model-bench tune --preset standard --max-concurrency 16 --max-rate 6 --dry-run
```

查看预估时长后，将 `--dry-run` 换为 `--exclusive` 执行。该参数只声明已取得窗口。寻优按合格 Goodput 峰值的 95% 选择最低实测档，然后复测持续表现和带压质量。自备配对题可加 `--dataset datasets/business.jsonl`，默认每类需要 300 道。

</details>

### 查看与对比报告

```bash
model-bench history
model-bench report --latest
```

`history` 列出最近的任务，`report --latest` 从已有数据重建报告，均不会重新发压。对比时把下面两个目录换成实际运行目录。

```bash
model-bench compare results/基线目录 results/对照目录 --output results/compare.html
```

也可用 `model-bench compare --targets q3,q4` 匹配两个目标最近的同类测试。版本、输入或配置存在影响可比性的差异时，报告保留原值，隐藏相对增幅。

<details>
<summary>读懂首字、吞吐和分位数</summary>

| 报告指标 | 统计口径 |
| --- | --- |
| 成功率 | 测量期发出的请求中，最终通过 HTTP、协议和计量检查的比例。超时、断流、空答或只有思考均计失败 |
| TTFT / 首答 | 首个有效正文、思考或工具分片的时间 / 首个可见正文的时间。角色和空分片不计 |
| TPOT / ITL | `(端到端耗时 − TTFT) / (输出 token 数 − 1)` / 相邻有效分片间隔。单 token 无 TPOT，非流式无 TTFT、TPOT、ITL |
| Goodput | 测量期发出且最终成功并满足适用延迟要求的请求数除以窗口秒数，包含排空时才完成的请求 |
| 完成 RPS、输入与输出 tok/s | 仅统计测量窗口结束前成功完成的请求及其 token，短窗口有边界效应 |
| 分位数 | 成功样本按最近秩法统计。少于 20 个有效样本时 P95 等于最大值，少于 1,000 个时 P99 仅供参考 |

默认短对话要求成功率至少 99%，P95 首字不超过 2 秒、TPOT 不超过 50 毫秒、端到端不超过 20 秒。其他场景见 [LIMITS](modelbench/config.py)。有有效输出但 `finish_reason=length` 的请求可计性能成功，答题评分按截断失败处理。

</details>

<details>
<summary>结果文件、退出码和中断续测</summary>

| 要查的内容 | 运行目录内的文件 |
| --- | --- |
| 汇总与图表 | `report.html`、`summary.json`、`point_metrics.csv`、`request_metrics.csv` |
| 配置和环境 | `manifest.json`、`config.yaml`、`environment.json`，压测计划另见 `plan.json` |
| 接口和题目 | `functional/cases.json`、`evaluation/scores.json` |
| 每一轮测量 | `performance/` 下的 `point.json`、`requests.jsonl`、`warmup.json`、`monitor.json` 和 `benchmark_data.db` |
| 分组结果 | `optimization/` 下的 `selection.json` |

退出码 `0` 表示所选流程完成，分数仍需对照验收标准。`1` 表示发现异常、缺测或未达标，`2` 表示配置、预检或执行错误，`124` 表示超过总时限，`130` 表示用户中断。

续测时在原命令后加 `--resume results/原运行目录`。保持配置、输入文件和参数一致。工具会重新预检、复用已完成的测量点，保留并重测中断的轮次。复算请区分 `phase=measure`、测量窗口和排空时间。分享报告前检查服务地址、业务题面和原生预测文件。

</details>

## 源码运行

需要修改场景、接入新题库或开发插件时，用 Python 3.12 和 uv 在本地运行。以下命令从克隆仓库开始，先预览，再按需执行。

```bash
git clone https://github.com/YMM19212/model-bench.git model-bench-src
cd model-bench-src
uv sync --frozen --python 3.12
uv run --frozen model-bench run --preset smoke \
  --url http://127.0.0.1:8000/v1 --model Qwen3-8B --dry-run
```

换成实际服务地址和模型 ID，去掉 `--dry-run` 即可发起测试。源码版的命令行参数与镜像相同，默认报告目录是当前目录下的 `results/`。项目也保留了 `modelbench` 命令别名。

<details>
<summary>按场景选 YAML 配置</summary>

| 配置文件 | 适用场景 |
| --- | --- |
| [openai.yaml](configs/openai.yaml) | 通用 OpenAI 兼容服务，明确指定并发和 RPS |
| [smoke.yaml](configs/smoke.yaml) | Qwen4 短测样例，带本地分词器和题库配置 |
| [adaptive.yaml](configs/adaptive.yaml) | 自适应预热、共享前缀、泊松到达 |
| [capacity.yaml](configs/capacity.yaml) | 单场景寻优，最多 8 并发和 6 RPS |
| [qwen4.yaml](configs/qwen4.yaml) | 多场景、多思考档与外部题库，另支持超长上下文专项 |

先复制到 `configs/<名称>.local.yaml`，修改服务地址、模型、能力和分词器路径。该后缀已排除在 Git 和源码发行包外。示例中的 `trust_local_tokenizer: true` 会执行本地分词器代码，仅在已审查对应文件后启用。复现 YAML 自带矩阵时省略 `--preset`，预设会覆盖部分场景和预算。

```bash
cp configs/openai.yaml configs/chat.local.yaml
# 编辑 configs/chat.local.yaml 后预览
uv run --frozen model-bench perf -c configs/chat.local.yaml --mode closed --dry-run
```

</details>

<details>
<summary>准备外部数据集与离线题包</summary>

```bash
uv run --frozen python scripts/prepare_datasets.py
uv run --frozen python scripts/prepare_datasets.py --download ceval cmmlu
```

第一行列出配置中的来源，第二行会联网下载指定快照。数据集有各自的许可和磁盘要求。默认落在 `local/datasets/`，给镜像使用时复制到 `~/model-bench/datasets/` 并保留原目录结构。IFEval、Multi-IF 等还需准备 NLTK 分词资源并指定 `NLTK_DATA`。

制作离线题包前，复制 `configs/qwen4.yaml` 为 `configs/qwen4.local.yaml`，修改服务和分词器配置，在 `evaluation.datasets` 中只保留已准备的题库。下例假设已准备 C-Eval，前两条命令打包和校验，最后一条会向服务发请求。

```bash
uv run --frozen python scripts/build_datasets.py -c configs/qwen4.local.yaml dist/offline-data
uv run --frozen python scripts/build_datasets.py --check dist/offline-data
uv run --frozen model-bench eval -c configs/qwen4.local.yaml --bundle dist/offline-data --datasets ceval
```

</details>

<details>
<summary>开发测试与 Python 离线安装</summary>

```bash
uv run --frozen pytest -q tests
uv run --frozen ruff check modelbench tests scripts
uv build
```

测试用本地 HTTP 模拟服务。[性能引擎](modelbench/engine.py) 使用 EvalScope 1.16.0 的负载策略、客户端和统计流水线，ModelBench 管理预热、稳态、排空和[分档测量](modelbench/tune.py)。上游用法见 [EvalScope 压测示例](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/examples.html)。[接口用例](modelbench/verify.py)的组织方式参考 [Kimi Vendor Verifier](https://github.com/MoonshotAI/Kimi-Vendor-Verifier)。

使用与离线机系统、架构、Python 版本均匹配的联网机执行 `bash scripts/build_offline.sh`。该脚本会复制整个 `configs/`，分发前检查本地配置和敏感信息。将 `dist/offline/` 复制到目标机，在该目录安装。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links wheels -r requirements.txt modelbench
.venv/bin/model-bench perf -c configs/openai.yaml --dry-run
```

</details>

## 构建镜像

在完成 `uv sync` 的源码目录中，准备 Docker BuildKit、Bash 和 curl。**按版本和目标架构选一条执行。**

| 目标架构 | Lite | Full |
| --- | --- | --- |
| Linux AMD64 | `bash packaging/build.sh lite amd64` | `bash packaging/build.sh full amd64` |
| Linux ARM64 | `bash packaging/build.sh lite arm64` | `bash packaging/build.sh full arm64` |

[构建脚本](packaging/build.sh)串行下载并校验基础镜像和依赖，单次下载限速 10 MB/s。缓存完整后可断网重建。构建时会启动目标架构的容器做检查，建议使用对应架构的主机。

产物在 `dist/`，包括 `.tar` 离线安装包和 `.sha256` 校验文件。镜像不含权重或分词器。如果本地存在 `local/qwen4/`，脚本会把指定分词器文件单独放进安装包。分发前检查授权及包内配置，安装见[离线安装指南](packaging/README.md)。

<details>
<summary>构建后联调与自动发布</summary>

同一架构的 Lite 和 Full 均已构建，且已准备可信的 `local/qwen4/` 分词器时，可以运行 `.venv/bin/python packaging/smoke.py`。脚本用回环模拟服务检查命令行、开闭环、能力评测和报告生成。

[GitHub Actions 工作流](.github/workflows/images.yml)在推送匹配程序版本的 `vX.Y.Z` 标签时，分别构建并检查 AMD64 和 ARM64 镜像，再将两种架构合并发布到 [GHCR](https://github.com/YMM19212/model-bench/pkgs/container/model-bench)。

</details>
