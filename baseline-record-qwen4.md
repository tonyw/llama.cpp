# Qwen4-35B-A3B 本地部署基线与优化记录

## 测试平台与方法

| 项目 | 配置 |
|---|---|
| GPU | RTX 4090 24GB，Ada sm_89，Windows WDDM |
| CPU / 内存 | Ryzen 7 5800X / 128GB |
| 驱动 / CUDA | 610.88 / 13.5 |
| 引擎 | `F:\src\llama.cpp`，基线 commit `d401502` + 本轮工作区优化，Release，CUDA Graph ON |
| 模型 | Qwen4-35B-A3B UD-IQ4_XS，29.84 GiB，两个 GGUF 分片 |
| DFlash2 | `dflash-Qwen4-35B-A3B-Q8_0.gguf` |
| 架构 | qwen4exp，41 层，混合 SSM + 全注意力，MoE 256 专家 top-8，HC，MTP，PLE |

三个固定负载为 short（计数，128 tokens）、code（Fibonacci，256 tokens）和 digits（pi，128 tokens），温度均为 0。除特别注明外，结果为同一服务进程内三次请求的中位数；首轮包含 MoE 缓存预热，因此同时保留首轮数据，不能把冷启动与热缓存结果混用。

本地代码修正：Qwen4Exp 的 DFlash2 目标特征从 HC 多流均值改为 attention mixer 输出。目标模型权重与主计算路径不变。

## 模型与显存账目

- PLE 表 `per_layer_token_embd.weight` 为 11.47 GiB，使用 IQ4_NL；放到 CPU 后可释放等量显存。
- 1M q4_0 K/V cache 约 6.16 GiB，FP8 K/V cache 约为其两倍。
- 模型本身大于 24GB 显存，必须结合 PLE 主机驻留与 MoE 专家 offload/cache。
- `mmap+mlock` 不走小批量 GPU 内 MoE cache 路径；`mlock` 将主机专家固定后，CUDA 可在图内查找、上传和填充专家缓存。这是 1M 性能提升的关键。

## 32K 上下文版本

### 基线与 MTP

| 配置 | short | code | digits |
|---|---:|---:|---:|
| 无投机基线 | 137 | 137 | 137 |
| MTP n=3 | 238 | 209 | 183 |
| MTP n=5 | 265 | 247 | 166 |
| MTP n=7 | 270 | 226 | 149 |

### DFlash2 + MoE cache

| 配置 | short | code | digits | 显存 |
|---|---:|---:|---:|---:|
| 35 层 CPU MoE，8 GiB cache，n=4 | 264.3 | 234.7 | 226.6 | 15.7 GiB |
| **20 层 CPU MoE，8 GiB cache，n=6，本轮最终复测** | **313.2** | **296.4** | **244.3** | **22.0 GiB** |

最终配置相对无投机基线提升约 2.29x / 2.16x / 1.78x，并全面超过 MTP n=5。最终启用 CUDA 异步特征交接、DFlash2 lattice 瘦身和 QSA 融合。32K 补测 6144 MiB cache 为 312.1 / 289.4 / 244.0，8192 MiB 三项均略高，因此保留 8192 MiB。

启动脚本：`C:\Users\wangx\Desktop\启动Qwen4-32K-optimized.bat`

```bat
-m <UD-IQ4_XS> --model-draft <DFlash2-Q8_0> -ngl 99 -c 32768 ^
--cache-type-k q4_0 --cache-type-v q4_0 --parallel 1 ^
--load-mode mlock --lazy-mode off ^
--override-tensor "per_layer_token_embd.weight=CPU" ^
--n-cpu-moe 20 --moe-cache-mib 8192 ^
--spec-type draft-dflash2 --spec-draft-n-max 6 ^
--flash-attn on --kv-unified
```

## 1M 上下文版本

### 参数与代码 A/B

所有结果均使用 UD-IQ4_XS 和 q4_0 KV。

| 配置 | short | code | digits |
|---|---:|---:|---:|
| 无投机基线 | 66 | 47 | 36 |
| DFlash n=4，mmap+mlock，无显式 CPU MoE | 104.5 | 68.2 | 48.2 |
| `GGML_CUDA_GRAPH_OPT=1` | 68.4 | 44.2 | 29.8 |
| mlock，30 层 CPU MoE，6 GiB cache，旧特征，n=4 | 266.5 | 174.8 | 116.5 |
| mlock，30 层 CPU MoE，6 GiB cache，attn_mix，n=4 | 244.4 | 197.4 | 192.4 |
| mlock，35 层 CPU MoE，8 GiB cache，attn_mix，n=4 | 238.1 | 211.6 | 200.1 |
| mlock，40 层 CPU MoE，12 GiB cache，attn_mix，n=4 | 130.8 | 113.2 | 101.8 |
| mlock，41 层 CPU MoE，12 GiB cache，attn_mix，n=4 | 131.1 | 115.4 | 100.6 |
| **mlock，35 层 CPU MoE，8 GiB cache，attn_mix，n=6，本轮最终复测** | **280.3** | **252.9** | **222.5** |
| 同上，n=7 | 298.6 | 254.3 | 214.2 |

n=7 的 short 更高，但 code/digits 下降，综合选择 n=6。`GGML_CUDA_GRAPH_OPT=1` 在本机明显回退，最终不启用。40/41 层 CPU MoE 也明显回退，最终选择 35 层。

最终 n=6 配置相对无投机基线约为 4.25x / 5.38x / 6.18x。最终复测值来自完整优化二进制；表格前面的历史 A/B 保留用于说明参数选择过程，不与最终值混为同一轮测量。

### DFlash2 特征源验证

在 30 层 CPU MoE、6 GiB cache、n=4 的相同条件下：

| 负载 | HC 多流均值接受率 | attention mixer 接受率 |
|---|---:|---:|
| short | 84.48% | 85.97% |
| code | 53.70% | 75.79% |
| digits | 23.74% | 64.09% |

NInfer 在 attention HC mix 后捕获目标特征，上游 llama.cpp PR #33879 也采用相同修正。实测接受率证明当前 DFlash2 GGUF 应使用 `attn_mix.cur`。

启动脚本：`C:\Users\wangx\Desktop\启动Qwen4-1M-optimized.bat`

```bat
-m <UD-IQ4_XS> --model-draft <DFlash2-Q8_0> -ngl 99 -c 1048576 ^
--cache-type-k q4_0 --cache-type-v q4_0 --parallel 1 ^
--load-mode mlock --lazy-mode off ^
--override-tensor "per_layer_token_embd.weight=CPU" ^
--n-cpu-moe 35 --moe-cache-mib 8192 ^
--spec-type draft-dflash2 --spec-draft-n-max 6 ^
--flash-attn on --kv-unified
```

## FP8 KV 与长上下文质量

FP8 测试使用上游 Qwen4Exp QSA K/V 缩放与 attention scale 传递的最小回移植。当前 GGUF 不含任何 KV cache 校准 scale 张量，因此 FP8 是未校准路径，不能仅凭启动成功判断精度。

`test-kv-cache.exe` 通过。32K、20 层 CPU MoE、8 GiB cache、DFlash2 n=6 下，FP8 的 short/code/digits 中位数为 349.8 / 275.1 / 249.6 tok/s；相对 q4_0 为 +10.6% / -5.2% / +4.0%，不作为当前默认部署。

最终二进制的 q4_0 86,076-token 恢复码测试通过，精确返回 `NEBULA-739184`；prefill 为 1030.1 tok/s，decode 为 73.7 tok/s，DFlash2 为 66 个草稿 token、接受 15 个。结果位于 `C:\Users\wangx\AppData\Local\Temp\qwen4-long-final-86k-imtop9s3\result.json`。

FP8 在 40 层 CPU MoE、4 GiB cache 下也实际分配了 1,048,576-token 上下文，并通过同一恢复码测试；prefill 为 946.9 tok/s，decode 为 61.5 tok/s，draft 为 16/60 accepted。结果位于 `C:\Users\wangx\AppData\Local\Temp\qwen4-long-fp8-j3o7pch3\result.json`。两次长 prompt 测试的 MoE 参数不同，不将速度差作为 KV 类型的单因素收益。FP8 服务初始化后显存余量降至 0 MiB，日志警告可能发生系统内存回退，因此不推荐该 1M 配置。单个恢复码通过也不足以证明未校准 FP8 全面无损。

## DFlash2 与 NVFP4 结论

- DFlash2 已在 32K 和 1M 落地，性能超过 MTP；不需要更换主模型量化。
- NInfer 官方 NVFP4 W4A4 路径面向 Blackwell，routed experts 还需离线激活校准。当前 RTX 4090 sm_89 + Windows 无法直接部署该路径，本机没有 NVFP4 实测结果。
- NInfer 官方 Qwen4 `.ninfer` 产物约 31.86 GiB，其中 PLE 约 10.73 GiB；其 RTX 5090 数据不能直接外推到 RTX 4090。

## 本轮源码优化与消融结论

1. **CUDA 异步特征交接：采用。** 默认使用 device event wait 交接 DFlash2 目标特征与 `h_nextn`，`LLAMA_DFLASH_ASYNC=0` 可回退。32K 三个负载收益 +0.6% / +0.8% / +1.0%，1M 为 +0.6% / +1.1% / +2.3%；开关组正文、reasoning 和接受率一致。
2. **DFlash2 lattice 行宽瘦身：采用。** 行宽由 hidden size 改为 `top_k * (top_k + 1)`，CPU 使用同一行宽寻址。32K 收益 -1.1% / +2.9% / +1.7%，1M 为 +3.0% / -0.1% / +2.2%；固定请求正文和 reasoning 一致。
3. **QSA 融合：继续采用基线已有能力。** 1M 容量、21,564-token 输入下，融合相对回退的 prefill 为 23.0x，decode 为 241.3x；两项融合一起关闭，不能拆分单项贡献。
4. **MoE cache：最终两个版本均使用 8192 MiB。** 自动调参器在大缓存档异常退出，没有采用自动推荐值；修复了其 free VRAM 重复扣减问题，最终容量由固定负载手工实测决定。
5. **自适应草稿长度：未采用，代码已撤回。** 最终请求级方案在 1M 三个负载下降 6.5% / 1.7% / 3.1%。
6. **PLE 增量 XOR 和数组复用：未采用，代码已撤回。** 21K prefill 下降 0.8%，86K 下降 1.0%。完整 PLE 异步流水线、完整 GPU selector 和新的动态卷积 kernel 也未采用。

完整单项数据、未采用项目原因和模型效果验证见 `ablation-report-qwen4.md`。

## 验证范围

- llama-server Release 编译与真实 OpenAI Chat Completions 请求。
- 32K/1M 固定负载吞吐、DFlash 接受率、显存占用。
- q4_0 与 FP8 的长上下文恢复码检索。
- 1M 配置已实际分配 1,048,576-token 上下文；长 prompt 质量测试不冒充完整 1M token 全量质量评估。
