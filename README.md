# ModelBench · 大模型服务测试工具

在固定部署上，分别回答三个问题。

- **接口可用吗？** 检查消息结构、流式协议、工具调用、思考模式、图片理解等实际使用路径。
- **答案达标吗？** 用可复核的标准答案、结构化字段和 EvalScope 数据集评分，并在候选负载下复测相同题目。
- **系统应该跑在哪一档？** 分别测量用户并发数和外部到达率，给出吞吐峰值、最大达标负载、性能拐点和通过复验的候选。

使用 Python 3.12 和 [EvalScope 1.16.0](https://github.com/modelscope/evalscope)。接口用例的组织方式参考 [Kimi Vendor Verifier](https://github.com/MoonshotAI/Kimi-Vendor-Verifier)。目标为 OpenAI 兼容的 `/v1/chat/completions`。工具只从客户端发请求并可选读取 Prometheus 指标，不修改模型服务或启动参数。

## 从 GitHub Container Registry 运行

镜像支持 Linux AMD64（x86_64）和 ARM64（aarch64）。两种架构共用以下标签，Docker 默认选择本机架构。Lite 用于性能、功能、业务题和长文检索，Full 增加 EvalScope 标准评测依赖。默认标签 `latest` 对应 Lite。复现实验时请固定版本或镜像摘要。

```bash
docker pull ghcr.io/ymm19212/model-bench:0.3.0-lite
docker pull ghcr.io/ymm19212/model-bench:0.3.0-full
docker run --rm ghcr.io/ymm19212/model-bench:0.3.0-lite --version
```

以下 Linux 示例仅预览。将模型 ID 和服务地址替换为实际值，确认测试窗口后去掉 `--dry-run`。容器退出后，宿主机 results 目录会保留报告。

```bash
mkdir -p results
docker run --rm --network host --user "$(id -u):$(id -g)" \
  -v "$PWD/results:/results" ghcr.io/ymm19212/model-bench:0.3.0-lite \
  run --preset smoke --model Qwen3-8B --url http://127.0.0.1:8000/v1 \
  --output-dir /results --dry-run
```

Docker Desktop 访问宿主机时可去掉 `--network host`，地址换为 `http://host.docker.internal:8000/v1`。Apple Silicon 默认使用 ARM64。若要在其他架构的机器上预下载 ARM64 镜像，可执行 `docker pull --platform linux/arm64 ghcr.io/ymm19212/model-bench:0.3.0-lite`。镜像不包含模型、分词器、用户配置或外部题库。需要精确长度时将对应分词器目录只读挂载到 `/tokenizer`，并给测试命令加 `--tokenizer /tokenizer`。服务密钥通过 Docker 的 `-e MODEL_API_KEY` 和程序的 `--api-key-env MODEL_API_KEY` 传入。

配置示例统一使用本机回环地址。建议把本地专用配置保存为 `configs/name.local.yaml`，该后缀已排除在 Git 和源码发行包外。请勿提交密钥、服务地址或包含业务内容的报告。

## Docker 离线版

常规压测推荐选 Lite。安装步骤、目录约定和运行示例见 [离线安装与使用](packaging/README.md)。配置和分词器放在宿主机。安装后直接执行以下命令。

```bash
model-bench --version
model-bench --input 4096 --output 512 --dry-run
# 核对配置和测试窗口后再发请求
model-bench check
model-bench --input 4096 --output 512
```

`model-bench` 省略子命令时执行 perf。显式输入长度需要匹配分词器，输出长度默认是生成上限。结果父目录用 `--output-dir`。原 Python 命令 `modelbench perf -c ... --output 目录` 仍支持非数字目录。Lite 用于性能、寻优、功能验证、业务题和中文长文检索，标准数据集请选择 Full。

## Qwen 现场流程 · 0.3.0

先用 `model-bench list presets` 查看内置方案。`list profiles`、`list suites`、`list datasets` 分别列出已适配的模板、功能组和常用题库名称。清单不表示相关题库已下载。

### 首次配置与切换

以下地址和模型名是示例，请替换为服务实际返回的模型 ID。初次连通只需服务地址和模型名称。精确长度、Standard 和 Full 需要提供与服务匹配的本地分词器。Docker 版将文件放在数据目录下的 `tokenizers/<模型名>`，例如 `tokenizers/Qwen3-8B/tokenizer.json`，同时放好 tokenizer_config、模型配置和适用的聊天模板。模型名含组织时按最后一段匹配。也可显式指定 `--tokenizer 目录`。首次部署请先核对模板，不要复制其他模型的分词器。

```bash
model-bench target add q3 --url http://127.0.0.1:8000/v1 --model Qwen3-8B
model-bench target list
model-bench target inspect q3
model-bench target use q3
model-bench doctor --local
model-bench doctor
model-bench run --preset smoke --dry-run
model-bench run --preset smoke
model-bench run --preset quick --dry-run
model-bench history
model-bench report --latest
```

`--target q3` 只在本次命令使用该目标。`target reset` 恢复默认 YAML，不删除目标。更新目标需要 `target add ... --replace`，会整体替换目标条目。`-c` 优先于当前目标，两者都要用时显式传 `-c 文件 --target q3`。目标提供连接信息和默认思考档，方案定义矩阵，最后应用显式命令行覆盖。更换模型会清除旧分词器、信任、部署和鉴权配置，更换地址也会清除旧鉴权和独占声明。鉴权用 `--api-key-env MODEL_API_KEY`，只保存变量名。容器中若采用其他变量名，另设宿主机 `MODELBENCH_KEY_ENV`。自定义分词器代码须审查后才能给对应路径加 `--trust-local-tokenizer`。

| 目标类型 | 模板 | 可用的 --thinking |
|---|---|---|
| Qwen2、Qwen2.5 Instruct | qwen2 | default |
| Qwen3 混合版、Qwen3.5、Qwen3.6 混合版 | qwen3 | default、off、on |
| Qwen3 Instruct、Qwen3-VL Instruct | qwen3-instruct | default |
| Qwen3 Thinking、Qwen3-VL Thinking | qwen3-thinking | default |
| Qwen4 现有部署 | qwen4 | default、off、low、high、xhigh |

新目标管理仅适配上述 Qwen 对话模板。别名或特殊版本用 `--model-profile` 明确指定。混合版使用本地推理服务的 chat_template_kwargs.enable_thinking，固定推理方式的模型不发送开关。参见 [Qwen3 模板](https://huggingface.co/Qwen/Qwen3-8B)、[Instruct 专版](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) 和 [Qwen3.5 部署](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)。具体服务是否启用推理解析器、视觉与工具能力，要用 verify 核实。向 `target add` 传 `--capabilities streaming,usage,parameters,multi_turn,thinking,tool_call,structured_output,ignore_eos` 将替换完整能力列表，按实情删改。视觉另加 vision，并行工具另加 parallel_tool_calls。未声明的可选项在报告中列为跳过。原有通用协议 YAML 保留兼容，不承诺其他家族的模板行为。

### 选择方案

| 命令 | 默认范围 | 用途 |
|---|---|---|
| run --preset smoke | 短对话并发 1，10 秒且至少 3 次，基础功能与每类 1 道题 | 首次联调 |
| run --preset quick | 短对话、普通对话、RAG，各测并发 1/2/4 和 0.5/1/2 RPS，单档至少 45 秒 | 精简回归 |
| run --preset standard | 按上下文过滤的混合负载，闭环最高 32，自动推导开环，关键功能和业务题 | 独占寻优 |
| run --preset full | 上下文和能力允许的场景、低复用和共享前缀、已配置思考档、全部功能、内置题与配置题库 | 全量验收，默认需要 Full 镜像 |
| soak --duration 8h | 单场景单负载，三段退化检查 | 持续稳定性 |

镜像 Lite/Full 决定可用依赖。`--preset` 决定测试方案，`--profile quick/full` 仅指定预算和用例深度。单独指定 `--profile full` 不会自动取得正式推荐。正式预算默认单档 180 秒且至少 200 次，关键点至少 3 轮，持续复测 1800 秒。Smoke 和 Quick 可在获准的共享窗口以固定档扫描，无正式容量结论。Standard、Full 的 run 与 tune 要求独占，预览时可先不加 `--exclusive`。Full 可能持续数天，先看 `estimate`、`errors`、`warnings`。预览只读取本地配置和资源，不调用目标。doctor --local 还会实际加载已配置的分词器，普通 doctor 会进一步请求模型。实际耗时还包括补样、复测、预热、排空和功能题。内置小题只用于核对流程，验收请准备有代表性的独立业务题。

```bash
model-bench doctor --preset standard
model-bench run --preset standard --max-concurrency 16 --max-rate 6 --dry-run
model-bench run --preset full --dry-run
model-bench perf --preset prefill --dry-run
model-bench perf --preset decode --dry-run
model-bench perf --mode both --concurrency 1,2 --rate 0.5,1 --duration 2m --repeat 3 --dry-run
model-bench perf --input 4096 --output 512 --requests 500 --seed 42 --dry-run
model-bench perf --traffic recovery --rate 4 --duration 3m --warmup 5 --dry-run
model-bench soak --concurrency 2 --duration 8h --max-time 9h --dry-run
model-bench eval --dataset ./business.jsonl --min-score 0.9
model-bench compare --targets q3,q4
```

- Prefill 扫描 1024/4096/8192/16384 输入与 1 个输出，Decode 使用 128 输入和 256/512/1024/2048 定长输出，后者需要声明 ignore_eos。使用 `--cache-mode low_reuse,shared_prefix --prefix-ratio 0.8` 对比复用场景。比例按文本材料设计，真实命中还受模板、分块和历史缓存影响。可用 `--corpus 文件` 替换中文材料。相同配置、档位、阶段与种子复用请求序列，服务残留缓存可能影响复测。显式 `--seed` 还会传给支持该参数的模型接口。
- `--requests` 用于按数量扫描，排除预热并计入最后一批完成时间。按时间测试用 `--duration` 和 `--min-requests`。单档上限 `--max-requests` 含预热，`--max-point-time` 设定单档补样时限（实际取该值与最低测量时长的较大值），`--max-time` 限制本次预检和测试，超时返回 124，保留已完成测量点，可用 `--resume` 续测。进度默认每 10 秒打印，用 `--progress-interval 0` 关闭。长稳和高并发需要预留内存与结果盘，单档请求、流式分片和开环计划会占用内存。先短测估算，按实际 RPS 调整保护上限。
- `--traffic ramp|step|burst|spike|recovery` 使用开环分段固定到达，`--rate` 是峰值。恢复模式按 25%、100%、25% 分三段，恢复段和初始段各至少 10 个请求时，若中位总延迟增加超过 30% 或 Goodput 下降超过 20% 则不通过。分段流量不参与容量选点。真实轨迹用 `perf --trace 文件 --trace-speed 1`。可分别配置 `--metrics-url` 采集 vLLM 和 `--hardware-url` 采集专属节点 DCGM Prometheus 指标，硬件值为地址暴露的所有设备中的最大值。客户端采样见 client.json。
- `--success-rate 0.99 --joint-rate 0.95` 分别约束协议成功和请求同时满足所有适用延迟要求的比例。报告单列单侧 95% 成功率下界，按独立二项样本估算，不能消除实际请求相关性。P95 少于 20 个有效样本时最近秩等于最大值。泊松稳态检查用窗口完成量相对计划到达量的比值计算变异系数。低于计划值的泊松样本可有效，但实发中位速率低于容差时不作为名义容量。
- 业务 JSONL 每行应含 category、prompt、expected，可以有 id。expected 支持字符串、数值或 JSON 对象。用 `--min-score` 设置所有分项最低分，也可在 YAML 的 evaluation.thresholds 按数据集设置。未设线只评分。用 `run --preset standard --dataset 文件 --business-probes --exclusive` 对同一批业务题进行单并发与带压配对，每类默认需 300 道。原有合成探针只检验有限的计算、抽取、工具或视觉任务。
- 预检不通过、实测未达标、显式指定功能组被跳过或功能全部跳过返回非零。进程成功不代表业务验收通过。综合报告另查功能覆盖、各项评分阈值和容量复验。两个目标均已执行同类测试时可按名称自动匹配最近记录，或手动指定两个运行目录。版本、输入指纹、配置等存在差异时只列原值，不显示相对增幅。

### 离线数据与分词器校验

在已准备本地数据的源码机上执行以下命令。只复制已配置的题库文件，保留原有目录结构。题库子集和评分配置仍从 YAML 读取。题包与结果都可能含有业务数据，请按权限保管。校验清单能发现文件变化，须另行验证来源可信。

```bash
python scripts/build_datasets.py -c configs/qwen4.yaml ./dist/offline-data
python scripts/build_datasets.py --check ./dist/offline-data
model-bench eval --bundle ./dist/offline-data --datasets business,ceval
python scripts/check_qwen.py --trust-local-qwen4 local/qwen4
```

### 从源码重新制作镜像

构建机需有可用的 Docker BuildKit、Bash、curl 和 Python 3.12（含 packaging）。请先用 uv sync 准备虚拟环境。使用其他解释器可设置 `PYTHON`。在项目根目录执行所需的一行，依赖下载串行限速 10,000,000 字节/秒，请勿并行启动两个构建。

```bash
bash packaging/build.sh lite amd64
bash packaging/build.sh full amd64
bash packaging/build.sh lite arm64
bash packaging/build.sh full arm64
```

[下载脚本](packaging/fetch.py) 从 Google 的 Docker Hub 缓存按固定摘要取 Python 3.12.16 slim-bookworm，从 uv.lock 选取 Linux CPython 3.12 依赖，逐个核验 SHA256。两版共享 local/docker 下的构建输入，缓存完整后可断网重建。[Dockerfile](Dockerfile) 分阶段安装，构建时关闭网络，镜像排除工具链、开发环境、构建输入、分词器、配置和测试记录。Lite 按实际性能调用路径裁剪上游依赖，仅供本工具使用。Full 保留锁定的运行依赖，构建时另做 pip check。升级锁文件或 EvalScope 后应复核两版。

输出为 dist 下的 tar 和 .sha256。独立分词器取自 local/qwen4 的指定文件，源码包不包含该目录。离线包按架构分别制作，请选择与目标 Docker 主机一致的架构。镜像打包后可用 [本地模拟联调脚本](packaging/smoke.py) 检验两版，需两版镜像、Docker、项目虚拟环境和 local/qwen4。脚本只在回环地址启动模拟服务，不使用实际模型。

```bash
.venv/bin/python packaging/smoke.py
```

## Python 版先跑一次

在项目根目录执行。`uv sync` 首次安装需要联网或已有依赖缓存，请先根据实际服务修改示例配置。

```bash
uv sync --frozen --python 3.12
uv run --frozen modelbench run --preset smoke -c configs/smoke.yaml --dry-run
uv run --frozen modelbench check -c configs/smoke.yaml
uv run --frozen modelbench run --preset smoke -c configs/smoke.yaml
```

`--dry-run` 只检查配置并列出计划。`check` 会真实请求模型。`smoke.yaml` 使用本地 Qwen4 示例地址，快测约两分钟，包含 4 会话的短时并发隔离检查。性能部分限定 1、2 并发和固定 1、2 RPS。每次测试打印独立的 `results/<时间>-<名称>-<短编号>` 目录。直接用浏览器打开其中的 `report.html` 即可离线查看。存在不兼容用例时，即便性能测试全部通过，进程也会返回 1。

| 配置 | 适用任务 | 负载与数据 |
|---|---|---|
| [smoke.yaml](configs/smoke.yaml) | 全链路验通 | 1,024 输入、最多 128 输出，关闭思考，短预热，内置小题集 |
| [adaptive.yaml](configs/adaptive.yaml) | 验证稳态识别与泊松调度 | 1,024 输入、64 定长输出，共享前缀，1/2 并发，目标 1.5 RPS，在途保护 8 |
| [capacity.yaml](configs/capacity.yaml) | 单场景自动寻优 | 1,024 输入、最多 256 输出，最多 8 并发和 6 RPS，开环速率由闭环校准 |
| [openai.yaml](configs/openai.yaml) | 其他 OpenAI 兼容服务 | 修改地址、模型、上下文和能力声明，再用 `perf` 测明确指定的档位 |
| [qwen4.yaml](configs/qwen4.yaml) | 独占测试窗口中的正式测量 | 两档思考、两种缓存、九个常规场景，另有超长专项。先预览和按场景试跑 |

**完整矩阵开销很大。** Qwen4 配置的闭环上限是 128 并发，开环上限是 100 RPS、256 在途，属于保护边界，不代表已验证的承载能力。建议先用 `--scene short_chat --mode closed` 验证本次部署和阈值。`exclusive: true` 是对测试窗口的人工声明，工具不会抢占服务、锁定 GPU 或驱逐其他用户。共享服务用 `exclusive: false` 和显式档位的 `perf`。

## 常用命令

```bash
# 接口验证与离线题目评分
uv run --frozen modelbench verify -c configs/smoke.yaml --profile full
uv run --frozen modelbench eval -c configs/smoke.yaml

# 只扫描，第二条测开环的独立到达
uv run --frozen modelbench perf -c configs/adaptive.yaml --mode closed
uv run --frozen modelbench perf -c configs/adaptive.yaml --mode open

# 寻优。含边界细测、关键点重复、持续测量及质量复验
uv run --frozen modelbench tune -c configs/smoke.yaml --exclusive
uv run --frozen modelbench tune -c configs/capacity.yaml --dry-run

# 查看完整矩阵，预览超长专项
uv run --frozen modelbench run -c configs/qwen4.yaml --profile full --dry-run
uv run --frozen modelbench run -c configs/qwen4.yaml --suite long-context --mode closed --dry-run

# 回放示例的原始时间间隔，不发请求。实际运行前修改 openai.yaml 的目标
uv run --frozen modelbench perf -c configs/openai.yaml --suite replay --dry-run
```

无预设时 `run` 依次执行预检、接口、能力和性能寻优。`perf` 不做复验。`tune` 只做预检、性能寻优与带压质量复验。`--scene` 可重复，`--mode` 可选 `closed`、`open` 或 `both`。无预设时 quick 优先取 YAML 中的短对话、RAG、混合场景，没有这三者则使用已配置场景。full 取所有已配置场景。真实多轮只走闭环，上一轮的实际回答进入下一轮历史。

```bash
# 将路径替换为实际运行目录。续测需要与原任务相同的命令、配置、模式和场景
uv run --frozen modelbench run --preset smoke -c configs/smoke.yaml --resume results/原运行目录
uv run --frozen modelbench report results/原运行目录
uv run --frozen modelbench compare results/基线目录 results/对照目录 --output results/对比.html
```

续测重做连通性预检，复用已落盘的完整测量点和完成的接口检查。未完成的性能目录保留为 `.interrupted-N` 并重测该轮。签名包含配置、运行参数、本地分词器与数据文件的路径、大小和修改时间。变更部署或输入文件后另起新任务。`report` 和 `compare` 只读已有测量数据，不重新发压。对比按场景、思考、缓存、模式和同一负载对齐，缺失档位留空。

## 如何测量

### 负载与预热

1. **预检**。检查 `/models`、模型别名、上下文上限、每个思考档的最小对话、usage、本地模板计数和可读的监控指标。首请求延迟仅表示测试开始时的观察值，服务可能早已被使用。
2. **场景预热**。各场景独立发送代表请求。每个闭环档位再预热至少 `max(min_requests, 2 × 并发)` 次，多轮按会话计。开环先按目标速率完成预热。默认排除预热重叠期，预热、过渡、稳态判定、测量分别标记。
3. **稳态判定**。默认每窗口至少 15 秒、10 个成功完成。连续 3 个窗口的完成 RPS 变异系数 ≤ 10%，首字中位数变异系数 ≤ 15%，并检查在途与等待队列未持续上升。非流式使用端到端延迟。超时标记无效。短测试的 `adaptive.yaml` 显式放宽门槛，`smoke.yaml` 仅固定预热。
4. **独立测量**。闭环维护固定并发，完成一个补一个。开环使用单调时钟和绝对到达时间，支持固定间隔、按随机种子生成的独立指数间隔、真实时间戳回放。开环连接池无并发闸门，到达在途保护上限直接停发并等待已发请求结束。两种模式独立给结论。
5. **窗口与排空**。同时满足测量时长和最少发出数才结束。`max_point_seconds` 限制补样时间，持续测试显式设置更长时长时以该时长为准。`max_requests` 包括该轮预热、稳态判定及测量。排空时间另计。独占且能读取指标时，下一轮前等待服务运行和排队数归零。
6. **保护与异常**。鉴权或路由不可用、连续三个错误、连续两个错误窗口超阈值，或开环在途数触顶会停止后续发压。样本不足、未进入稳态、漏测混合子场景、长度计量异常、调度滞后或实发数量偏离窗口计划超限均标为无效。短窗口的泊松波动可能很大，请结合实际到达率判读。

### 指标和推荐规则

| 指标 | 统计口径 |
|---|---|
| 成功率 | 测量窗口内发出并最终通过 HTTP、协议和计量检查的请求占比。超时、断流、空答及只有思考的返回计失败 |
| TTFT / 首答 | 流式首个有效正文、思考或工具函数分片的时间 / 首个可见正文时间。角色和空分片不计 |
| TPOT / ITL | `(端到端耗时 − TTFT) / (输出 token 数 − 1)` / 相邻有效分片时间间隔。单 token 无 TPOT，非流式无 TTFT、TPOT、ITL |
| Goodput | 窗口内发出且最终成功、各项适用延迟均达标的请求数 ÷ 窗口秒数。计入排空后才返回的请求 |
| 完成 RPS、输入及输出 tok/s | 测量请求中，窗口结束前成功完成的请求数、输入和输出 token 总量分别除以窗口秒数。短窗口有边界效应 |
| 服务端监控 | 可选读取 `/metrics`。等待队列与 KV 使用率取峰值，排队、prefill、decode、前缀命中和 MTP 接受率按窗口内计数器增量计算。缺失或回退不补零 |
| 分位数 | 成功样本使用最近秩法。P99 少于 1,000 个样本仅供参考。单卡吞吐为总输出除以声明的设备数 |

默认交互目标为成功率 ≥ 99%，短对话 P95 首字 ≤ 2 秒、TPOT ≤ 50 ms、端到端 ≤ 20 秒。各场景默认值见 [config.py](modelbench/config.py) 的 `LIMITS`，YAML 以毫秒指定。可加 `p95_visible_ms` 限制思考后首答。自定义场景的目标整组覆盖默认值，未填写的可选门槛不参与检查。混合负载分别检查每个子场景，任一失败则该档不通过。`finish_reason=length` 有实际有效输出时可计性能成功，质量评分视为截断失败。

- 闭环按倍数递增或使用 `closed.levels`。自动开环以闭环最大完成 RPS 的 20%、40%、60%、80%、90%、100%、110%、125% 选点。仅指定开环且没有配置 `open.rates` 时会先做闭环校准。
- `tune` 在达标边界、目标比例边界、峰值及拐点附近插点。闭环细化到相邻并发，开环细化到相对差约 5%，受 `max_refinements` 限制。连续三次输出吞吐和 Goodput 增幅都不超过 5% 时可结束闭环粗扫。
- 同一档位取有效重复轮次的中位数。关键点及邻档会复测，所有轮次均需有效且达标。峰值吞吐可来自未达标档位。最大达标负载上方没有有效失败档时，用 `≥` 表示下界。拐点要求连续两段输出吞吐相对增幅除以负载相对增幅均低于 0.2，且首字 P95 累计上升至少 30%。
- **候选为达到最高合格 Goodput 的 95% 的最低实测合格负载**。例如 24 和 32 并发分别达到 95 和 100 有效请求/秒，先复验 24。候选接受持续测量和质量复验。降到低于目标比例的负载只列为备选。没有达标点、保护停发、质量不确定或样本不足时不输出正式推荐。
- `full` 正式推荐要求独占窗口、启用自适应预热和重叠排除、配置本地分词器、关键档至少 3 轮、每轮至少 180 秒和 200 个请求、持续至少 1,800 秒、启用质量复验且每类默认 300 对。持续阶段检查队列和分段退化。长输出、低速率、超长文本可能需要增大样本时间及数量预算。快测仅提供候选。
- 配对题先单并发评分，再在相同候选负载下用探针替换约每 4 个请求中的 1 个，多轮仅在末轮插入。按计算、抽取、工具或视觉分别对齐题号，配对重采样 1,500 次，95% 区间上界不超过默认 2 个百分点才通过。探针通常较短，独立列出，不参与性能选点。基线与带压正确率均须达到 optimization.quality_floor（默认 80%）。正式复验还要求新增错误率的单侧 95% Clopper–Pearson 上界满足下降限制。即便无新增错误，100 对的上界仍为 2.95%，至少 149 对才可能通过 2 个百分点门槛。

## 请求构造与扩展

- `model_profile: openai` 使用通用参数。`qwen4` 通过 `chat_template_kwargs` 指定思考档和历史思考保留。`off` 建议写为 `"off"`，兼容 YAML 的布尔解析。不同档独立报告。
- `tokenizer_path` 指向与服务匹配的本地分词器。目标长度包含聊天模板，不包含额外图片的视觉 token 或多轮后续历史。Qwen4 的可信本地实现需要 `tokenization_qwen4.py`、`encoding_qwen4.py`、`tiktoken.model` 和配置文件。仅在信任本地代码时开启 `trust_local_tokenizer`。项目的 `local/qwen4` 不含模型权重，不打进镜像，从源码制作的离线包仅在已准备该目录时附带此分词器。
- `natural` 使用自然停止并记录实际输出长度。未配分词器时输入按字符近似生成，最终以服务 usage 为准。`fixed` 要求本地分词器及 `ignore_eos` 能力，通过 `min_tokens` 和 `ignore_eos` 尽量固定长度，再校验实测数。缺少 usage 时仅对可分词的普通文本进行本地估算。
- 默认中文语料按长度填充。`performance.corpus` 可指定 UTF-8 纯文本。`low_reuse` 在前部插入变化编号，`shared_prefix` 在后部变化。只控制输入模式，实际缓存命中以服务指标为准。`performance.shapes` 可增改场景长度，`mix` 是混合权重。默认混合短对话、RAG、长文、长输出为 50/25/15/10。
- 普通题集中的长文检索快测 1K、8K，完整模式增加 32K。`run --suite long-context` 单独测试 128K、256K、接近上下文上限的多深度检索与性能，自动跳过超出上限的长度。近上限留 512 个输出 token 和 64 个余量。专项最多 4 并发、8 在途，`perf` 仅测性能。
- 回放格式见 [trace.jsonl](configs/trace.jsonl)。每行包含 `timestamp`（秒或带时区的 ISO 时间）、`scenario`、`body`。按时间排序并归零，`trace_speed: 2` 压缩间隔为一半。仅保留生成参数白名单，重写目标模型，剔除请求头，遮蔽常见号码、邮箱和密钥，图片限本地 data URL。回放不另加预热，不用于给出最优档。Qwen4 使用 [专用轨迹](configs/trace-qwen4.jsonl) 显式关闭思考，避免短输出预算被思考用完。仍需事先对文本及图片脱敏。

## 功能与能力评测

`verify` 区分 `PASS`、`FAIL`、`ERROR` 和未声明能力的 `SKIP`。覆盖协议、非流式和 SSE、参数拒绝、停止条件、用量、会话隔离、真实工具调用参数拼接及模拟结果回填、结构化 JSON、思考和视觉。工具仅模拟，不执行模型提出的外部操作。指定函数调用时独立校验 `finish_reason=tool_calls`。完整模式增加自动、必选工具、更多思考档、多图、表格及中文 OCR。系统无可用中文字体时可设置 `MODELBENCH_CJK_FONT` 指向字体文件。

内置 [业务题](modelbench/assets/business.jsonl) 和 [选择题](modelbench/assets/mcq/service_val.jsonl) 仅用于流程验证。自定义业务 JSONL 使用 `evaluation.business_file`，每题一行，`expected` 可为文本、对象或数组。

```json
{"id":"ticket-001","category":"工单分类","prompt":"在排水和公交中选择类别，只返回类别名。公交车到站不停。","expected":"公交"}
```

文本去首尾空白后精确匹配。对象要求原始回答可直接解析为 JSON，并与期望一致。字段准确率及 F1 另行剥离 Markdown 围栏后计算。评分完成与答案正确分列。中文长文检索将六位标记放在不同深度，使用精确匹配。选择题及其他标准集由 EvalScope `TaskConfig + run_task` 执行。结果分任务展示。

### 准备可选题库

`evaluation.offline: true` 时，未就绪的外部题库标为 `SKIP` 并给出目录提示。以下脚本默认仅列出当前安装版本的 ModelScope 来源，`--download` 会在联网机下载明确点名的快照。大型视觉和长文数据集需单独规划磁盘。外部题库有各自的授权条件。

```bash
uv run --frozen python scripts/prepare_datasets.py
uv run --frozen python scripts/prepare_datasets.py --download ceval cmmlu
```

将快照放在 `local/datasets/<评测集名>` 并按 [qwen4.yaml](configs/qwen4.yaml) 设置 `dataset_args.<名称>.dataset_id`。保留相应仓库的本地目录结构，按需要指定 `subset_list`。只测已准备的集合时同步修改 `evaluation.datasets`。IFEval、Multi-IF 等依赖 NLTK 分词资源，可在联网机使用 `uv run --frozen python -m nltk.downloader -d local/nltk_data punkt_tab punkt` 准备，再设置 `NLTK_DATA`。使用自定义业务题时，请留意 EvalScope 原生预测文件可能包含题面和生成内容。

## 结果目录与退出码

| 位置 | 内容 |
|---|---|
| `report.html`、`summary.json`、`point_metrics.csv`、`request_metrics.csv` | 可独立打开的中文图表、机器可读汇总、逐轮和逐请求计量。JSON 为内部必备索引 |
| `manifest.json`、`config.yaml`、`environment.json` | 任务状态、配置快照、预检和计量校准。硬件和部署参数来自配置声明 |
| `functional/cases.json`、`evaluation/scores.json` | 用例结果、分任务分数，原生 EvalScope 任务另有预测及审阅明细 |
| `performance/<模式>/<场景组合>/<轮次>/` | `point.json`、`requests.jsonl`、`monitor.json`、`warmup.json`、`benchmark_data.db` 和 EvalScope 原生统计 |
| `optimization/<场景组合>/selection.json` | 各档位中位数、候选、边界、复验和最终状态 |

性能请求明细不记录提示全文或答案正文，时间戳来自同一进程的单调时钟，仅可用于相对间隔。主报告使用精确定义的测量窗口，EvalScope 原生统计使用其自身起止时间。复算时请核对 `phase=measure`、`window` 和 `drain_s`。密钥只通过 `target.api_key_env` 引用的环境变量提供。测试输出可能包含内网地址、路径和原生题库内容，分享前请检查。

- `0` 表示所选流程正常结束，能力得分可能低于满分。
- `1` 表示有接口失败、评测缺失或错误、触发保护、整组没有达标档，或寻优未得到可用候选。个别超出 SLO 的高压档仍可作为容量边界。
- `2` 表示配置、预检或执行错误。`130` 表示用户中断。已经完成的轮次会保留。

## 集成、测试和交付

`modelbench/engine.py` 固定使用 EvalScope 1.16.0 的闭环、开环、多轮策略、HTTP 客户端、消费流水线、SQLite 与汇总函数。注册的插件负责协议采样，外层时钟控制稳态、停止与排空。直接调用这些接口可控制每轮计量边界，未修改上游源码。升级 EvalScope 前应重跑集成测试。`analysis.py` 与 `tune.py` 负责统计和决策，`verify.py`、`evaluate.py`、`quality.py` 分别负责接口、能力和配对，`report.py` 负责导出。

```bash
uv run --frozen pytest -q
uv run --frozen ruff check modelbench tests scripts
uv build
```

本地测试使用回环 HTTP 模拟服务，不访问真实推理端。源码压缩包包含配置、测试、脚本和锁文件。wheel 包含 CLI、模板和内置题。`scripts/build_offline.sh` 在联网机按当前平台构建离线 wheel 目录，需与目标机器的系统、架构和 Python 版本匹配。将 `dist/offline` 拷贝到目标机后在该目录执行下列命令，另行放入自己的分词器和外部题库。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links wheels -r requirements.txt modelbench
.venv/bin/modelbench perf -c configs/openai.yaml --dry-run
```
