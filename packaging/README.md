# ModelBench 离线安装与使用

支持 Linux AMD64（x86_64）和 ARM64（aarch64），需 Bash 和可运行 Linux 容器的 Docker。现场无需 Python、互联网、CUDA、模型权重或 GPU。镜像通过 HTTP 测试已有推理服务。正式性能数据请在原生架构的发压机采集。

## 安装和预览

复制一个版本的 tar 与同名 .sha256 到服务器。以下以 AMD64 Lite 离线包为例。ARM64 主机请使用 ARM64 离线包，并将示例文件名、目录名和本地镜像标签中的 `amd64` 换成 `arm64`。

```bash
sha256sum -c model-bench-0.3.0-lite-linux-amd64.tar.sha256
tar -xf model-bench-0.3.0-lite-linux-amd64.tar
cd model-bench-0.3.0-lite-linux-amd64
bash install.sh
model-bench --version
model-bench --input 4096 --output 512 --dry-run
```

安装脚本校验内部文件，执行 docker load，写入宿主机命令和初始配置，只预览矩阵。重复安装保留原有配置、同名分词器和结果。普通用户需有 Docker 权限，若找不到命令，执行 `export PATH="$HOME/.local/bin:$PATH"`。

| 运行安装脚本的账号 | 命令目录 | 数据目录 |
|---|---|---|
| root | /usr/local/bin | /data/model-bench |
| 普通用户 | ~/.local/bin | ~/.local/share/model-bench |

安装时可通过 `MODELBENCH_BIN`、`MODELBENCH_HOME` 覆盖这两处。容器沿用当前用户 UID/GID，请确保运行者能写 results。卸载用同一账号和目录设置执行 `bash uninstall.sh`，保留数据和镜像。

## 配置服务

数据目录下的 `configs/default.yaml` 是日常配置。随包示例使用本地 Qwen4 服务 `http://127.0.0.1:8000/v1`、`qwen4-35b-a3b` 和关闭思考，默认按共享服务处理。先核对地址、型号、上下文、分词器、能力声明。更换模型请同时更换分词器和模板，推荐用 target add 管理 Qwen 模板。只有信任并检查过的本地分词器代码才可开启信任选项。镜像不含分词器。若离线包未附分词器，请单独提供。

- 参数优先于 YAML。指定 `-c /path/model.yaml` 会整体改用该配置，其余字段取程序默认值。YAML 中的路径相对其所在目录，命令行路径相对宿主机当前目录。
- 自动只读挂载 configs、tokenizers、datasets、fonts。结果写在 results。自定义 YAML 放在 configs 最方便，外部 YAML 的同目录也会只读挂载，其他相邻目录需放入上述数据目录或用 `--tokenizer` 指定。用 `--output-dir` 另指定可写结果目录。勿将配置与输出放在同一个只读目录。
- 服务要求鉴权时在配置中指定 `api_key_env: MODEL_API_KEY`，宿主机通过环境变量注入。自定义名称用 `--api-key-env MY_KEY` 或 `MODELBENCH_KEY_ENV=MY_KEY` 配合 YAML，勿把密钥写入镜像或配置文件。只对可信目标启用。
- Linux 默认使用 host 网络，Docker Desktop for Mac 使用 bridge，访问 Mac 本机服务时把地址中的 127.0.0.1 改成 host.docker.internal。可用 `MODELBENCH_NETWORK` 指定已有网络。
- 中文 OCR 需要将合法可用字体放到 fonts/NotoSansCJK-Regular.ttc，或设置 `MODELBENCH_CJK_FONT` 为宿主机字体路径。缺少字体会标记跳过。可选 Prometheus 指标通过 `--metrics-url` 指定。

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

## 常用命令

以下命令除带 `--dry-run` 的示例外会请求目标服务。压测前确认服务、窗口和负载边界。

```bash
model-bench check
model-bench --input 4096 --output 512
model-bench perf --input 4096 --output 512 --concurrency 1,2,4,8 --duration 180 --warmup auto
model-bench perf --mode open --input 4096 --output 512 --rate 1,2,4 --arrival poisson --max-inflight 32
model-bench --input 1024,4096 --output 128,512 --fixed-output --warmup 10 --repetitions 2 --dry-run
model-bench verify --suite tool_call,thinking,vision --profile full
model-bench eval --datasets business,needle_haystack
model-bench tune --exclusive --mode open --input 4096 --output 512 --max-concurrency 128 --max-rate 100 --ttft 2000 --tpot 50 --dry-run
model-bench perf -h
```

指定长度的 perf 默认单并发、低前缀复用、第一档思考强度，输入含对话模板。只设一项时另一项取 4096 或 512。多长度为笛卡尔积。输出是上限，定长还要 `--fixed-output` 和服务支持 min_tokens、ignore_eos。预览不加载分词器，真正执行前先用 check 校验。默认预热按三个稳定窗口判定，关闭用 `--warmup off`。指定数字为最少预热请求量。快测单档默认至少 30 秒、20 个测量请求。--duration 单位为秒，--ttft、--tpot、--e2e 单位为毫秒。--repetitions 在 perf 中控制每档轮数，在 tune 中控制关键档总轮数。

自动寻优须取得独占测试窗口后再加 `--exclusive`。开环未指定速率时，寻优先闭环校准。选择达标请求吞吐达到达标峰值 95% 的最低实测档，再做持续测量及质量复验。快测仅供参考。正式寻优用 `--profile full`，预算更高。镜像版本和测试档位相互独立。

Lite 支持压测、寻优、功能验证、业务题、中文长文检索与离线报告。Full 另含原项目的 EvalScope 标准评测依赖，内置 general_mcq，外部数据集和部分专项资源需按需提供。安装 Full 的步骤与 Lite 相同，将文件名中的 lite 换为 full。两版都安装时最后一次安装决定默认版本，临时切换用 `MODELBENCH_IMAGE=model-bench:0.3.0-full-amd64 model-bench eval --datasets general_mcq`。

报告目录以命令打印的绝对路径为准，含 report.html、summary.json，性能测试另有 CSV、逐请求 JSONL 和 SQLite。使用 `model-bench report 运行目录` 重建，`model-bench compare 基线目录 对照目录` 比较。退出码 0 为完成，1 为测试发现异常或未达标，2 为配置或执行失败。Docker 本身的错误保留其退出码。
