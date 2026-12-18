# Qwen4-35B-A3B 本地 llama.cpp 推理引擎优化实践

> 测试平台：RTX 4090 24GB、Ryzen 7 5800X、128GB 内存、Windows
>
> 主模型：Qwen4-35B-A3B UD-IQ4_XS
>
> 目标：不更换主模型量化，在 32K、300K、600K、1M 上下文容量下提高生成速度，并控制长输入首 token 延迟。

## 1. 这项工作做了什么

Qwen4-35B-A3B 的 UD-IQ4_XS 模型约 29.84GiB，单张 24GB RTX 4090 无法把全部权重和长上下文 KV cache 同时留在显存中。因此，这项工作不是简单地“把模型加载到 GPU”，而是同时解决四个问题：

1. **模型放不下**：把 PLE 大表和部分 MoE 专家放到主机内存，在 GPU 中缓存热点专家。
2. **逐 token 生成慢**：使用 DFlash2 块式投机解码，让主模型一次验证多个候选 token。
3. **长上下文计算重**：启用模型已有的 QSA 稀疏注意力与融合 kernel，减少无效注意力计算。
4. **不同上下文没有通用参数**：分别扫描 CPU MoE 层数、GPU 专家缓存和草稿长度，保留各容量下的均衡配置。

最终形成四套可启动配置。主模型始终保持 **UD-IQ4_XS**，线上配置始终使用 **q4_0 K/V cache** 和 **DFlash2 n=6**。

![显存与内存分工](qwen4-optimization-images/01-memory-architecture.png)

## 2. 先理解几个名词

| 名词 | 本文中的含义 |
|---|---|
| MoE | 混合专家模型。每个 token 只激活部分专家，Qwen4-35B-A3B 为 256 个专家中选择 top-8。 |
| CPU MoE 层数 | `--n-cpu-moe` 指定多少层的专家权重驻留主机内存，不表示整个 Transformer 层都在 CPU 上计算。 |
| MoE cache | GPU 中的专家缓存。路由选中的专家如果命中缓存，就不必再次从主机内存上传。 |
| PLE | 模型中的逐层 token embedding 大表。本模型的这部分约 11.47GiB，放到 CPU 可以为 KV 和专家缓存释放显存。 |
| DFlash2 | 块式草稿模型。它提出一组候选 token，主模型验证后决定接受哪些候选。`n=6` 是草稿长度上限，不是每步一定接受 6 个 token。 |
| QSA | 模型的稀疏注意力路径。它选择重要 KV 块并保留尾部，再执行注意力，避免对所有历史位置做完整计算。 |
| Prefill | 处理输入 prompt 的阶段，主要影响长输入的首 token 延迟。 |
| Decode | 逐个生成输出 token 的阶段，本文用 tok/s 表示速度。 |
| TTFT | 从客户端发送请求到收到第一个正文或 reasoning 流式 token 的耗时。 |

## 3. 优化过程：从可用基线到四套部署配置

### 3.1 建立固定负载和无投机基线

为了避免“换一组提示词就快很多”的假象，整个过程使用三个固定负载：

- **short**：从 1 数到 50，最多生成 128 tokens。
- **code**：编写动态规划 Fibonacci 函数，最多生成 256 tokens。
- **digits**：输出 pi 的前 200 位数字，最多生成 128 tokens。

除特别说明外，均为单请求、单序列、`temperature=0`，同一服务进程内运行三次，decode 取中位数。冷启动第一轮单独记录，不与热缓存结果混用。

| 上下文容量 | short 基线 | code 基线 | digits 基线 |
|---|---:|---:|---:|
| 32K | 137.0 | 137.0 | 137.0 |
| 1M | 66.0 | 47.0 | 36.0 |

单位为 tok/s。这里的 1M 表示分配了 1M 上下文容量，输入仍是短 prompt。

### 3.2 先测 MTP，再切换到 DFlash2

32K 下先测试 llama.cpp 已有的 MTP 投机解码：

| 配置 | short | code | digits |
|---|---:|---:|---:|
| 无投机 | 137 | 137 | 137 |
| MTP n=3 | 238 | 209 | 183 |
| MTP n=5 | 265 | 247 | 166 |
| MTP n=7 | 270 | 226 | 149 |

MTP 能提高速度，但草稿变长后 code/digits 下降。随后接入 DFlash2，利用其一次产生一个候选块的执行方式，最终 32K 配置相对 MTP n=5 快约 **19.4% / 17.5% / 44.6%**，因此最终使用 DFlash2，而不是 MTP。

### 3.3 修正 DFlash2 的目标特征来源

最初 Qwen4Exp 把 Hyper-Connections 多流均值作为 DFlash2 的目标特征。参考 NInfer 的特征捕获位置和上游实现后，本地改为在 attention mixer 后导出 `attn_mix.cur`。

相同参数下的接受率变化：

| 负载 | HC 多流均值 | attention mixer 输出 |
|---|---:|---:|
| short | 84.48% | **85.97%** |
| code | 53.70% | **75.79%** |
| digits | 23.74% | **64.09%** |

这项修改的目的不是改变主模型输出，而是让草稿模型看到训练时所对应的目标特征。code 和 digits 接受率显著提高，也解释了这两类负载后续的 decode 收益。

### 3.4 建立 CPU + GPU 内存层级

内存布局采用三项组合：

- `--override-tensor "per_layer_token_embd.weight=CPU"`：把约 11.47GiB 的 PLE 表放到 CPU。
- `--n-cpu-moe N`：把指定层的专家权重放到主机内存。
- `--load-mode mlock --lazy-mode off --moe-cache-mib N`：固定主机专家内存，并在 GPU 中缓存热点专家。

这组调整在 1M 初版接入时带来 **155.0% / 156.3% / 141.7%** 的组合提升。它是 `mlock`、CPU MoE 和 GPU cache 的共同结果，不能把全部收益归给其中某一个开关。

### 3.5 启用长上下文 QSA 融合

QSA fused top-k mask 和 KV row-list attention 是基线代码已经存在的能力，不是本项目新写的算法。本项目负责启用、验证和消融。

在 1M 上下文容量、21,564-token 真实输入下，将两项融合一起回退：

| 指标 | 关闭两项融合 | 开启两项融合 | 倍数 |
|---|---:|---:|---:|
| Prefill | 43.0 tok/s | **991.0 tok/s** | **23.0x** |
| Decode | 0.308 tok/s | **74.3 tok/s** | **241.3x** |

两组都正确返回恢复码。因为两项融合是一起关闭的，所以不能拆分每一项各自的收益。

### 3.6 做低风险代码消融，再扫描四种上下文参数

最后保留两项通用代码优化：CUDA 异步特征交接和 DFlash2 lattice 行宽瘦身。随后分别对 32K、300K、600K、1M 做参数选择。300K 和 600K 共实测 21 组配置，并补充流式 TTFT 和 86K 真实输入验证。

## 4. llama.cpp 中具体改了哪些代码

代码状态分为两层：提交 `d401502` 中的本地修改，以及之后仍在工作区中的优化。下面按功能说明，区分“最终启用”“仅诊断”和“实验支持”。

### 4.1 DFlash2 特征源修正：最终启用

**位置**：`src/models/qwen4exp.cpp:507`

**修改内容**：

- 删除 `hc_stream_mean` 的多流均值导出方式。
- 在 attention mixer 后，将 `attn_mix.cur` 写入 `res->t_layer_inp[il]`，供 DFlash2 草稿模型读取。

**目的**：提高草稿与目标模型的特征匹配程度，从而提高候选接受率，减少浪费的草稿计算。

**是否改变主模型权重或 KV 精度**：没有。

### 4.2 CUDA 异步特征交接：最终启用

**位置**：`src/llama-context.cpp:31`、`src/llama-context.cpp:2414`、`src/llama-context.cpp:2435`

**修改内容**：

- 新增 `llama_backend_supports_async_handoff`，检查后端是否为 CUDA，并确认设备支持异步执行和 event。
- 对目标层特征 `layer_inp` 和 `h_nextn`，使用 `ggml_backend_event_wait` 在设备队列中等待生产者完成。
- 不满足条件时保留原来的 `ggml_backend_event_synchronize` 主机同步路径。
- 默认开启，可通过 `LLAMA_DFLASH_ASYNC=0` 回退。

**目的**：让 GPU 自己等待依赖事件，避免 CPU 每轮停下来等待 GPU，减少目标模型和草稿模型交接时的同步停顿。

**数值语义**：只改变等待方式，不改变特征内容、候选生成或主模型验证。

### 4.3 DFlash2 lattice 行宽瘦身：最终启用

**位置**：`src/models/dflash2.cpp:17`、`src/models/dflash2.cpp:189`、`src/models/dflash2.cpp:193`、`common/speculative.cpp:1663`、`common/speculative.cpp:1766`

**修改内容**：

原实现每行真正使用的数据只有：

```text
top_k 个候选 ID + top_k² 个转移分数 = top_k × (top_k + 1) 个元素
```

但图输出被 padding 到整个 hidden size，再回读到 CPU。现在：

- 将 `n_embd_out_impl` 设置为 `row_used = top_k × (top_k + 1)`。
- 删除无用的 `ggml_pad`，按实际行宽分配和 reshape lattice。
- CPU path walk 从模型读取 `selector_row_size`，用相同的紧凑行宽寻址。

**目的**：减少无效显存分配、图节点数据量和 GPU 到 CPU 的回读量。

**数值语义**：候选 ID、转移分数、路径选择和验证规则保持不变。

![DFlash2 优化路径](qwen4-optimization-images/02-dflash2-pipeline.png)

### 4.4 显存与 KV 落点诊断：已加入，不直接提高速度

**位置**：`src/llama-context.cpp:967`、`src/llama-kv-cache.cpp:284`

**修改内容**：

- 所有 buffer 分配后，打印每个 GPU 的剩余显存和总显存。
- 剩余显存低于 512MiB 时输出警告，提示 Windows 可能发生系统内存回退和 PCIe 分页。
- 检测 KV buffer 位于主机内存时输出明确警告。

**目的**：解释“服务能启动但突然很慢”的原因。1M 调参中，显存余量是否接近零是判断配置可用的重要依据。

### 4.5 Qwen4Exp FP8 KV 实验支持：代码保留，最终部署未使用

**位置**：`src/models/qwen4exp.cpp:1070`、`src/models/qwen4exp.cpp:1107`、`src/llama-context.cpp:4629`、`tests/test-kv-cache.cpp`

**修改内容**：

- 允许 Qwen4Exp 初始化 FP8 KV cache。
- 写入 KV 前应用模型提供的 K/V scale，并把 scale 传入 attention。
- 更新 KV cache 测试覆盖。

**目的**：验证 FP8 KV 是否能进一步节省显存并提高速度。

**最终结论**：当前 GGUF 不包含 KV cache 校准 scale，未校准路径不能证明全面无损；1M 测试中显存余量还降到 0MiB。因此最终四套配置全部使用 q4_0 KV。代码支持存在不等于线上启用了 FP8。

### 4.6 MoE 自动调参器显存估算修复：工具修正

**位置**：`scripts/moe-cache-tune.py:513`

**修改内容**：同一设备出现多条 free VRAM 日志时保留最大值，避免草稿模型加载后的较低 free 值覆盖初始值，再重复扣减目标模型占用。

**目的**：让可用显存估算基于目标模型加载前的真实空间。实际日志中初始 free 为 23040MiB，修复前会误用草稿加载后的 7440MiB。

自动调参器随后仍在大缓存档启动时异常退出，所以最终参数来自固定负载手工扫描，不来自自动推荐。

### 4.7 基准工具：已加入

**位置**：`bench_qwen4.py`、`bench_concurrent.py`

**功能**：通过真实 OpenAI Chat Completions 请求测量固定负载、prefill、decode 和并发表现。后续流式基准进一步加入 TTFT、正文与 reasoning 收集，以及 DFlash 草稿接受统计。

### 4.8 哪些关键能力是启用的现有功能

| 能力 | 本项目做了什么 |
|---|---|
| DFlash2 / MTP 框架 | 接入实际模型、修正 Qwen4Exp 特征源、扫描草稿长度。 |
| QSA fused top-k mask + KV row-list attention | 启用并做长输入开关消融。 |
| MoE cache | 调整 CPU 层数、缓存容量、加载模式，并修复调参器估算。 |
| PLE tensor override | 将 PLE 表放到 CPU，释放约 11.47GiB 显存。 |
| q4_0 KV、Flash Attention、unified KV | 作为四套最终配置的共同基础。 |

## 5. 两项保留代码优化的单项收益

### 5.1 CUDA 异步特征交接

| 上下文 | 负载 | 主机同步 | CUDA 异步 | 收益 |
|---|---|---:|---:|---:|
| 32K | short | 309.0 | 310.9 | **+0.6%** |
| 32K | code | 289.3 | 291.5 | **+0.8%** |
| 32K | digits | 241.1 | 243.4 | **+1.0%** |
| 1M | short | 282.7 | 284.5 | **+0.6%** |
| 1M | code | 258.8 | 261.6 | **+1.1%** |
| 1M | digits | 215.1 | 220.1 | **+2.3%** |

开关组的固定请求正文、reasoning 和 DFlash 接受率完全一致。

### 5.2 lattice 行宽瘦身

| 上下文 | 负载 | 修改前 | 修改后 | 收益 |
|---|---|---:|---:|---:|
| 32K | short | 320.0 | 316.6 | **-1.1%** |
| 32K | code | 288.6 | 297.0 | **+2.9%** |
| 32K | digits | 241.7 | 245.8 | **+1.7%** |
| 1M | short | 268.2 | 276.3 | **+3.0%** |
| 1M | code | 253.4 | 253.0 | **-0.1%** |
| 1M | digits | 212.5 | 217.1 | **+2.2%** |

六个负载中四个提高、一个基本持平、一个下降 1.1%，因此保留。固定请求正文和 reasoning 一致。

![代码优化消融](qwen4-optimization-images/04-code-ablation.png)

这些百分比是单项 A/B 结果，不能相加，也不能替代与无投机基线的总收益。

## 6. 参数调优：最终为什么这样选

### 6.1 四套最终参数

| 参数 | 32K | 300K | 600K | 1M |
|---|---:|---:|---:|---:|
| `-c` | 32768 | 307200 | 614400 | 1048576 |
| `--n-cpu-moe` | 20 | 25 | 35 | 35 |
| `--moe-cache-mib` | 8192 | 8192 | 10240 | 8192 |
| `--spec-draft-n-max` | 6 | 6 | 6 | 6 |
| K/V cache | q4_0 / q4_0 | q4_0 / q4_0 | q4_0 / q4_0 | q4_0 / q4_0 |
| 启动显存 | 约 22.0GiB | 22592MiB | 23069MiB | 约 23.5GiB |

共同参数：

```bat
-ngl 99 --parallel 1 --load-mode mlock --lazy-mode off
--override-tensor "per_layer_token_embd.weight=CPU"
--spec-type draft-dflash2 --flash-attn on --kv-unified
--cache-type-k q4_0 --cache-type-v q4_0
```

### 6.2 CPU MoE 层数不是越多越好

更多 CPU MoE 层会释放显存，但也增加主机专家访问和缓存压力：

- 32K 最终选择 20 层。
- 300K 在 20、25、30、35 层中，25 层的综合表现更均衡。
- 600K 和 1M 选择 35 层。
- 1M 的 40/41 层 CPU MoE + 12GiB cache 比 35 层 + 8GiB 慢约 **45% 到 50%**，未采用。

### 6.3 GPU 专家缓存不是越大越好

32K 和 1M 扫描 4352、6144、8192MiB 后，8192MiB 的综合结果最好。

300K 下，25 层从 8192 增加到 10240MiB：

- 三个短负载 decode 几何平均只提高约 **0.9%**。
- code 从 294.9 降为 261.6 tok/s。
- 86K 输入 TTFT 从 55.297 秒增加到 56.797 秒。
- 86K prefill 从 1557.3 降为 1516.0 tok/s。

所以 300K 选择 8192MiB。600K 则选择实测更均衡的 10240MiB。

### 6.4 DFlash2 草稿长度选择 n=6

- 1M 从历史 n=4 改为 n=6，三项提高 **18.4% / 21.9% / 13.1%**。
- 1M n=7 的 short 更高，但 code/digits 下降。
- 600K n=7 相比 n=6 的三项几何平均只高约 **0.3%**，digits 却下降约 **6.6%**。
- 300K n=7 也提高 code、降低 digits。

因此四个版本都保留 n=6，优先保证不同负载的均衡性。

### 6.5 其他参数结论

- 普通 CUDA Graph 保持开启；`GGML_CUDA_GRAPH_OPT=1` 在 1M 三项下降 **34.5% / 35.2% / 38.2%**，未采用。
- MoE cache misses 不分给 CPU 计算：小缓存校准中 CPU share=0 为 58.1 tok/s，share=0.5 和 0.95 分别只有 21.6 和 12.1 tok/s，因此最终 share=0。
- `--parallel 1`：当前目标是单请求低延迟，没有用多序列吞吐替代单流速度。

## 7. 不同上下文上的性能

### 7.1 短请求 decode

| 上下文 | short | code | digits | 相对各自无投机基线 |
|---|---:|---:|---:|---:|
| 32K | **313.2** | **296.4** | **244.3** | +128.6% / +116.5% / +78.3% |
| 300K | **319.4** | **294.9** | **240.2** | 本轮未重测无投机基线 |
| 600K | **360.7** | **296.1** | **228.3** | 本轮未重测无投机基线 |
| 1M | **280.3** | **252.9** | **222.5** | +324.7% / +438.1% / +518.1% |

单位为 tok/s。

![四种上下文容量吞吐](qwen4-optimization-images/03-decode-by-context.png)

注意：600K 的 short 高于 32K 不表示“上下文越大必然越快”。四套配置的 MoE/cache 参数不同，32K/1M 与 300K/600K 也来自不同测试轮次；该图用于展示各部署版本的实测状态，不是纯上下文长度单因素曲线。

### 7.2 300K 和 600K 的短请求 TTFT

| 上下文 | short/code/digits 热态中位 TTFT | short/code/digits 冷启动首轮 TTFT |
|---|---|---|
| 300K | 78 / 78 / 78 ms | 438 / 140 / 125 ms |
| 600K | 94 / 94 / 94 ms | 578 / 187 / 141 ms |

TTFT 是流式客户端实测。32K 和 1M 的早期固定负载测试没有采集该字段，因此不补写估算值。

### 7.3 86K 真实输入性能

测试输入为 86,076 tokens，在文档 60% 位置插入恢复码 `NEBULA-739184`，要求模型只返回该代码。

| 配置 | TTFT | Prefill | Decode | DFlash accepted/drafted | 恢复码 |
|---|---:|---:|---:|---:|---|
| 300K，25 层 / 8192MiB / n=6 | **55.297s** | **1557.3 tok/s** | **90.4 tok/s** | 15 / 66 | 正确 |
| 600K，35 层 / 10240MiB / n=6 | **80.719s** | **1066.6 tok/s** | **86.0 tok/s** | 21 / 78 | 正确 |
| 1M，35 层 / 8192MiB / n=6 | 未采集 | **1030.1 tok/s** | **73.7 tok/s** | 15 / 66 | 正确 |

32K 容量无法容纳这条 86K 输入，因此没有对应结果。

![86K 长输入性能](qwen4-optimization-images/05-long-context.png)

这些结果说明不同容量配置都能处理同一条真实长输入，但不构成完整 300K、600K 或 1M token 输入的质量评估。

## 8. 是否影响模型效果

### 8.1 最终实际使用的优化

| 项目 | 是否使用 | 对模型效果的影响与验证 |
|---|---|---|
| UD-IQ4_XS 主模型 | 使用，基线已有 | 本身是有损量化，本项目没有更换或重新量化主模型。 |
| q4_0 KV | 使用，基线已有 | 本身是有损 KV 压缩，本项目没有从高精度 KV 切换到 q4_0。 |
| DFlash2 n=6 | 使用 | 草稿提出候选，UD-IQ4_XS 主模型验证并决定最终提交；日志有真实 accepted 统计。 |
| attn_mix 特征修正 | 使用 | 改变草稿输入特征，接受率提高；主模型权重和主计算路径不变。 |
| CUDA 异步交接 | 使用 | 不改变数值内容；32K/1M 开关组正文、reasoning、接受率一致。 |
| lattice 行宽瘦身 | 使用 | 只删除 padding 和无效回读；32K/1M 固定请求正文、reasoning 一致。 |
| MoE 层数与 cache 容量 | 使用 | 不改变专家权重精度；各容量组固定请求正文、reasoning 一致。 |
| QSA 融合 | 使用 | 不增加量化损失；21K 开关组均正确返回恢复码，但不声称所有输入 bitwise 一致。 |

结论：**在本轮固定请求和长输入检索中，没有发现最终代码优化新增明确的效果下降。** 主模型量化和 q4_0 KV 的有损性属于原部署基线。

### 8.2 验证边界

已验证：

- 固定 short/code/digits 请求的正文、reasoning 和草稿接受统计。
- 21K QSA 开关恢复码检索。
- 300K、600K、1M 配置的 86K 恢复码检索，均精确返回 `NEBULA-739184`。
- Release 构建、真实 llama-server 请求和 `test-kv-cache.exe`。

尚未验证：

- 完整 300K、600K、1M token 输入的质量。
- 多位置、多恢复码、多轮长对话和大型准确率数据集。
- 困惑度或所有输入的逐 token bitwise 一致性。

## 9. 做了实验但最终没有采用的优化

| 项目 | 最终状态 | 原因 |
|---|---|---|
| 自适应 DFlash 草稿长度 | 未采用，代码撤回 | 请求级方案在 1M 三项下降 6.5% / 1.7% / 3.1%；请求内变长还会反复建图。 |
| PLE 增量 XOR 与临时数组复用 | 未采用，代码撤回 | 21K prefill 下降 0.8%，86K 下降 1.0%。 |
| 完整 PLE 双窗口异步流水线 | 未采用 | 只测过主机哈希准备，没有实现并验证完整异步流水线。 |
| 完整 GPU selector | 未采用 | 当前只做了 lattice 瘦身；完整设备侧路径输出还涉及采样分布等价处理。 |
| 新动态卷积 kernel | 未采用 | 需要专用 kernel、跨后端一致性和真实 shape 验证。 |
| FP8 KV | 未用于最终部署 | 未校准路径不能证明全面无损；性能有正有负，1M 显存余量降到 0MiB。 |
| NVFP4 | 未采用 | 需要 `.ninfer` 转换和离线校准；NInfer W4A4 路径面向 Blackwell，本机为 RTX 4090 Ada。 |
| NInfer 引擎 | 未替换 llama.cpp | 仅参考特征捕获、内存层级和 kernel 设计，最终服务仍运行 llama.cpp。 |
| `GGML_CUDA_GRAPH_OPT=1` | 未采用 | 1M 三种负载下降约 35% 到 38%。 |
| 40/41 层 CPU MoE + 12GiB cache | 未采用 | 相比 35 层 + 8GiB 下降约 45% 到 50%。 |

## 10. 部署入口与详细证据

### 启动脚本

- `C:\Users\wangx\Desktop\启动Qwen4-32K-optimized.bat`
- `C:\Users\wangx\Desktop\启动Qwen4-300K-optimized.bat`
- `C:\Users\wangx\Desktop\启动Qwen4-600K-optimized.bat`
- `C:\Users\wangx\Desktop\启动Qwen4-1M-optimized.bat`

每套脚本都会停止旧服务，启动 llama-server、GPU monitor proxy 和看板：

- llama.cpp server：`http://127.0.0.1:8082`
- Web UI + GPU proxy：`http://127.0.0.1:8080`
- 引擎状态、硬件指标和日志看板：`http://127.0.0.1:8083`

### 详细报告

- [基线与历史优化记录](baseline-record-qwen4.md)
- [完整消融实验与模型效果说明](ablation-report-qwen4.md)
- [300K / 600K 全部 21 组参数结果与 TTFT](context-300k-600k-tuning.md)

## 11. 总结

这次优化的主要收益来自三个层次：

1. **算法执行方式**：DFlash2 块式投机解码和正确的 `attn_mix` 特征，让主模型验证更多有效候选。
2. **内存层级**：PLE 放 CPU、部分 MoE 专家驻留主机、GPU 缓存热点专家，使 24GB 显存能够同时容纳模型计算和长上下文 KV。
3. **工程细节**：QSA 融合处理长输入，CUDA event wait 减少主机同步，紧凑 lattice 减少无效数据回传，再按上下文容量选择 MoE 和 cache 参数。

最终不是用单一“最快参数”覆盖所有场景，而是保留四套配置：32K 适合日常低延迟，300K 在当前 86K 实测中首 token 最快，600K 提供更大的中间档容量，1M 提供最大上下文容量。所有版本都继续使用 UD-IQ4_XS 和 q4_0 KV，并把长输入效果验证的范围明确限定在实际完成的测试内。
