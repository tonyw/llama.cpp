# Qwen4-35B-A3B 优化与消融实验报告

## 1. 最终用了什么

最终仍使用 llama.cpp。基线提交为 `d401502`，本轮保留的工作区代码改动只有四项：CUDA 异步特征交接、DFlash2 lattice 行宽瘦身、对应的 CPU 行地址调整、MoE 调参器显存估算修复。

| 项目 | 32K 版本 | 1M 版本 |
|---|---|---|
| 主模型 | Qwen4-35B-A3B UD-IQ4_XS | 同一个 UD-IQ4_XS |
| KV cache | q4_0 K/V | q4_0 K/V |
| 上下文容量 | 32,768 tokens | 1,048,576 tokens |
| 投机解码 | DFlash2，n=6，实际启用 | DFlash2，n=6，实际启用 |
| PLE | 放 CPU | 放 CPU |
| CPU MoE | 20 层 | 35 层 |
| GPU MoE cache | 8192 MiB | 8192 MiB |
| CUDA 异步特征交接 | 默认启用 | 默认启用 |
| DFlash2 lattice 瘦身 | 启用 | 启用 |
| QSA fused top-k mask + KV row-list attention | 启用 | 启用 |
| Flash Attention、`kv-unified`、`mlock` | 启用 | 启用 |

最终没有使用 FP8 KV、NVFP4、MTP、自适应草稿长度、PLE 增量哈希、完整 PLE 异步流水线、完整 GPU selector 或新的动态卷积 kernel。原因见第 4 节。

## 2. 最终性能

固定负载：

- **short**：计数，最多生成 128 tokens。
- **code**：Fibonacci 代码，最多生成 256 tokens。
- **digits**：输出 pi 的数字，最多生成 128 tokens。
- 单请求、单序列、temperature=0；同一服务进程内请求三次，取 decode 中位数。

| 上下文 | 负载 | 无投机基线 | 最终复测 | 最终相对基线 |
|---|---|---:|---:|---:|
| 32K | short | 137.0 | **313.2** | **+128.6%** |
| 32K | code | 137.0 | **296.4** | **+116.5%** |
| 32K | digits | 137.0 | **244.3** | **+78.3%** |
| 1M | short | 66.0 | **280.3** | **+324.7%** |
| 1M | code | 47.0 | **252.9** | **+438.1%** |
| 1M | digits | 36.0 | **222.5** | **+518.1%** |

单位为 tok/s。1M 固定负载测试分配了 1M 上下文容量，但请求本身是短 prompt；长输入结果另见第 5 节。

最终 32K/8192 MiB 配置显存约 22.0 GiB，1M/8192 MiB 配置显存约 23.5 GiB。1M 配置仍会出现显存余量很低的警告，但实测速度高于较小 cache，因此保留 8192 MiB。

## 3. 本轮采用的优化及单项收益

### 3.1 CUDA 异步特征交接：已采用

代码位置：`src/llama-context.cpp`。CUDA 后端能力满足要求时，目标特征和 `h_nextn` 使用 device event wait，避免主机同步；Metal 和其他后端保留原路径。默认开启，`LLAMA_DFLASH_ASYNC=0` 可关闭。

| 上下文 | 负载 | 主机同步 | CUDA 异步 | 收益 |
|---|---|---:|---:|---:|
| 32K | short | 309.0 | 310.9 | **+0.6%** |
| 32K | code | 289.3 | 291.5 | **+0.8%** |
| 32K | digits | 241.1 | 243.4 | **+1.0%** |
| 1M | short | 282.7 | 284.5 | **+0.6%** |
| 1M | code | 258.8 | 261.6 | **+1.1%** |
| 1M | digits | 215.1 | 220.1 | **+2.3%** |

开关两组的所有固定请求正文、reasoning 和 DFlash 接受率完全一致。第一次同步对照曾出现异常低速，未用于计算收益；上表使用重新测得的稳定同步组。

### 3.2 DFlash2 lattice 行宽瘦身：已采用

代码位置：`src/models/dflash2.cpp` 和 `common/speculative.cpp`。

原实现每行只使用 `top_k + top_k^2` 个 float，却 padding 到整个 hidden size 再回读。现在直接分配和回读实际行宽，CPU 按新的行宽寻址。它减少无用数据和 padding，不改变候选、转移分数、采样或主模型验证。

| 上下文 | 负载 | 修改前 | 修改后 | 收益 |
|---|---|---:|---:|---:|
| 32K | short | 320.0 | 316.6 | **-1.1%** |
| 32K | code | 288.6 | 297.0 | **+2.9%** |
| 32K | digits | 241.7 | 245.8 | **+1.7%** |
| 1M | short | 268.2 | 276.3 | **+3.0%** |
| 1M | code | 253.4 | 253.0 | **-0.1%** |
| 1M | digits | 212.5 | 217.1 | **+2.2%** |

六个负载中四个提高、一个基本持平、一个下降 1.1%，因此保留。32K 和 1M 的所有固定请求正文与 reasoning 均逐项一致。

### 3.3 QSA 融合：最终启用，但不是本轮新开发

QSA fused top-k mask 和 KV row-list attention 在基线代码中已经存在。本轮用临时开关强制回退，测完后删除开关，最终继续启用融合。

1M 上下文容量、21,564-token 输入、同一恢复码请求：

| 指标 | 关闭两项融合 | 开启两项融合 | 融合/回退 |
|---|---:|---:|---:|
| prefill | 43.0 | 991.0 | **23.0x** |
| decode | 0.308 | 74.3 | **241.3x** |

单位为 tok/s。这是两项融合合并关闭的对照，不能拆成每一项各自的收益。两组都精确返回 `NEBULA-739184`。

### 3.4 MoE cache：保留手工实测容量，修复调参器估算

`scripts/moe-cache-tune.py` 原来会把草稿上下文报告的较低 free VRAM 覆盖目标模型加载前的初始值，随后再减一次目标模型占用。现在对同一设备保留最大的 free 值。真实日志验证：初始 free 为 23040 MiB，不会再误用草稿加载后的 7440 MiB。

自动调参在小缓存校准后，于大缓存档启动时异常退出，没有产生可采用的自动推荐值。最终容量由以下固定负载实测决定。

| 上下文 | cache MiB | short | code | digits |
|---|---:|---:|---:|---:|
| 32K | 4352 | 310.2 | 274.2 | 235.3 |
| 32K | 6144 | 319.7 | 294.9 | 245.2 |
| 32K | **8192** | **316.6** | **297.0** | **245.8** |
| 1M | 4352 | 217.1 | 176.2 | 178.8 |
| 1M | 6144 | 266.8 | 223.8 | 210.1 |
| 1M | **8192** | **276.3** | **253.0** | **217.1** |

最终二进制又补测了 32K：6144 MiB 为 312.1 / 289.4 / 244.0，8192 MiB 为 **313.2 / 296.4 / 244.3**。8192 三项都略高，因此两个版本最终都保留 8192 MiB。

所有容量组的固定请求正文和 reasoning 均一致。CPU share=0.5 和 0.95 在小缓存校准负载中只有 21.6 和 12.1 tok/s，share=0 为 58.1 tok/s，因此最终不把 misses 分给 CPU 计算。

## 4. 本轮没有采用的优化，以及原因

### 4.1 自适应 DFlash 草稿长度：未采用，实验代码已撤回

最终版本每个请求只根据上一请求的完整接受率调整一次，1M 结果如下：

| 负载 | 固定 n=6 | 自适应长度 | 变化 |
|---|---:|---:|---:|
| short | 288.1 | 269.3 | **-6.5%** |
| code | 255.4 | 251.1 | **-1.7%** |
| digits | 223.5 | 216.6 | **-3.1%** |

另外两种实现也测过：请求内变长因反复建图下降 30.9% / 38.4% / 42.4%；请求边界更新但请求内多次改 pending 为 300.4 / 254.6 / 212.8，仍有负载下降且结果振荡。最终保留固定 n=6。

### 4.2 PLE 增量 XOR 和临时数组复用：未采用，代码已撤回

| 输入 | 修改前 prefill | 修改后 prefill | 变化 |
|---|---:|---:|---:|
| 21,564 tokens，三次中位数 | 922.4 | 914.8 | **-0.8%** |
| 86,076 tokens | 1049.7 | 1039.0 | **-1.0%** |

两组都返回正确恢复码，86K 的输出和草稿接受数一致，但没有测到性能收益。增量 XOR 的串行依赖可能抵消了减少乘法和分配的收益。最终恢复原实现。

完整 NInfer 式 PLE 双窗口、独立传输 stream 和跨批 event 流水线也未采用；本次只测了主机哈希准备，不能把它写成已经实现异步 PLE 流水线。

### 4.3 完整 GPU selector：未采用

当前采用的是 lattice 行宽瘦身，CPU 仍执行路径 walk。完整 GPU selector 还需要设备侧路径输出，以及采样时 q 分布的等价处理，属于更大的数值与后端改动，本次没有用不完整实现替代它。

### 4.4 动态卷积融合：未采用

当前 DFlash2 卷积仍使用现有 ggml 图。简单删除 `repeat` 受广播方向限制；NInfer 式融合需要专用 kernel、跨后端一致性测试和真实 shape 性能验证。本次没有加入未验证的自定义算子。

### 4.5 其他未采用项目

| 项目 | 最终是否使用 | 实测结果或原因 |
|---|---|---|
| MTP | 没用 | 已测 n=3/5/7；最终使用更快的 DFlash2。 |
| DFlash2 n=7 | 没用 | 1M short +5.9%，但 code -1.4%、digits -5.4%，保留 n=6。 |
| `GGML_CUDA_GRAPH_OPT=1` | 没用 | 1M 三种负载下降 34.5% / 35.2% / 38.2%；普通 CUDA Graph 仍开启。 |
| 40/41 层 CPU MoE + 12 GiB cache | 没用 | 相比 35 层/8 GiB 下降约 45% 到 50%。 |
| FP8 KV | 没用 | 32K short/code/digits 为 +10.6% / -5.2% / +4.0%；1M 显存余量降到 0 MiB，且未校准路径不能证明全面无损。 |
| NVFP4 | 没用 | 需要 `.ninfer` 转换和离线校准；NInfer W4A4 路径面向 Blackwell，本机是 RTX 4090 Ada。 |
| NInfer 引擎 | 没用 | 最终仍运行 llama.cpp；NInfer 只作为源码设计参考。 |

## 5. 是否影响模型效果

### 5.1 最终配置中本身就有有损压缩

- **UD-IQ4_XS 是有损主模型量化。** 本轮没有更换或重新量化主模型。
- **q4_0 KV 是有损 KV 压缩。** 原基线已经使用 q4_0，本轮没有从高精度 KV 改成 q4_0。
- **DFlash2 实际启用。** 草稿模型提出候选，UD-IQ4_XS 主模型验证并决定最终输出；服务日志有实际 draft accepted 统计。

### 5.2 本轮保留的代码优化没有增加新的量化损失

| 项目 | 实现是否改变权重或 KV 精度 | 已做的一致性验证 |
|---|---|---|
| CUDA 异步交接 | 不改变，只改变等待方式 | 32K/1M 开关组正文、reasoning、接受率全部一致 |
| lattice 瘦身 | 不改变，只删除无用 padding 和回读 | 32K/1M 所有固定请求正文、reasoning 全部一致 |
| MoE cache 容量 | 不改变专家权重精度，只改变缓存容量 | 4352/6144/8192 各组正文、reasoning 全部一致 |
| QSA 融合 | 不增加量化；不同 kernel 可能有浮点舍入差异 | 21K 开关组均精确返回恢复码；不声称所有输入 bitwise 一致 |

**结论：在本轮固定请求和长输入检索中，没有发现最终配置新增明确的效果下降。** 未采用的 PLE、自适应长度、FP8、NVFP4 不影响最终服务。

### 5.3 最终长输入验证

最终二进制、1M 上下文容量、q4_0 KV、86,076-token 输入：

- 精确返回 `NEBULA-739184`。
- prefill：**1030.1 tok/s**。
- decode：**73.7 tok/s**。
- DFlash2：66 个草稿 token，接受 15 个。

验证范围不包括完整 100 万 token 输入、多位置恢复码、困惑度或大型任务准确率集，因此不承诺所有输入都绝对无损。

## 6. 主要历史优化结果

以下项目已在基线提交中启用，不是本轮新增：

| 优化 | 关键实测结论 |
|---|---|
| DFlash2 | 32K 最终配置相对 MTP n=5 快约 19.4% / 17.5% / 44.6%；1M 初版接入相对无投机提高 58.3% / 45.1% / 33.9%。 |
| attn_mix 特征修正 | 接受率 short 84.48% -> 85.97%，code 53.70% -> 75.79%，digits 23.74% -> 64.09%；速度变化为 -8.3% / +12.9% / +65.2%。 |
| `mlock` + CPU MoE + GPU cache | 1M 初版组合调整提高 155.0% / 156.3% / 141.7%；这是组合收益，不能全归给 `mlock`。 |
| DFlash2 n=6 | 1M 从 n=4 改为 n=6 提高 18.4% / 21.9% / 13.1%。 |
| PLE 放 CPU | 释放约 11.47 GiB 显存，为 KV 和 MoE cache 留空间。 |

## 7. 测试环境与证据

| 项目 | 配置 |
|---|---|
| GPU | RTX 4090 24GB，Ada sm_89，Windows WDDM |
| CPU / 内存 | Ryzen 7 5800X / 128GB RAM |
| 引擎 | `F:\src\llama.cpp`，Release，基线提交 `d401502` + 本报告所述工作区改动 |
| 主模型 | Qwen4-35B-A3B UD-IQ4_XS |
| 草稿模型 | `dflash-Qwen4-35B-A3B-Q8_0.gguf` |
| 构建与测试 | Release 构建成功，`test-kv-cache.exe` 通过，`git diff --check` 通过 |

关键结果目录：

- CUDA 异步：`C:\Users\wangx\AppData\Local\Temp\qwen4-async-handoff-off-repeat-1m-2blws4xo`、`qwen4-async-handoff-on-1m-ye7lg4o0`、`qwen4-async-handoff-off-32k-nqppa1gl`、`qwen4-async-handoff-on-32k-frexuo5q`
- 自适应最终组：`C:\Users\wangx\AppData\Local\Temp\qwen4-adaptive-final-1m-n6to7-0j5pslme`
- PLE：`C:\Users\wangx\AppData\Local\Temp\qwen4-ple-repeat-before-21k-2y5fmi3r`、`qwen4-ple-repeat-after-21k-incnybtj`、`qwen4-long-ple-before-86k-1yacnav0`、`qwen4-long-ple-after-clean-86k-b66ck5qx`
- lattice：`C:\Users\wangx\AppData\Local\Temp\qwen4-lattice-before-clean-32k-vl90ahsq`、`qwen4-lattice-after-clean-32k-sd53wkju`、`qwen4-lattice-before-clean-1m-tkd83g7c`、`qwen4-lattice-after-clean-1m-r9d917eg`
- QSA：`C:\Users\wangx\AppData\Local\Temp\qwen4-long-qsa-off-21k-4dj5d1qt`、`qwen4-long-qsa-on-21k-1uo1rojd`
- 最终 32K：`C:\Users\wangx\AppData\Local\Temp\qwen4-final-32k-8192-afcy2dh0`
- 最终 1M：`C:\Users\wangx\AppData\Local\Temp\qwen4-final-1m-5qnu6f2x`
- 最终 86K：`C:\Users\wangx\AppData\Local\Temp\qwen4-long-final-86k-imtop9s3`

最终启动脚本：

- `C:\Users\wangx\Desktop\启动Qwen4-32K-optimized.bat`
- `C:\Users\wangx\Desktop\启动Qwen4-1M-optimized.bat`
