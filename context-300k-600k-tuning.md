# Qwen4-35B-A3B 300K and 600K context tuning

Date: 2026-12-18

## Conclusion

The best balanced configurations in this search are:

| Allocated context | CPU MoE layers | GPU expert cache | DFlash2 draft max | Short/code/digits decode (tok/s) | Short/code/digits warm median TTFT (ms) | Startup VRAM |
|---|---:|---:|---:|---:|---:|---:|
| 300K (307200 tokens) | 25 | 8192 MiB | 6 | 319.4 / 294.9 / 240.2 | 78 / 78 / 78 | 22592 / 24564 MiB |
| 600K (614400 tokens) | 35 | 10240 MiB | 6 | 360.7 / 296.1 / 228.3 | 94 / 94 / 94 | 23069 / 24564 MiB |

These are the best balanced results in the tested matrix, not a proof of optimality over the full parameter space. Decode and TTFT medians are calculated independently over three runs.

Common settings: Release llama.cpp, Qwen4-35B-A3B UD-IQ4_XS main weights, q4_0 K and V cache, per-layer token embedding on CPU, DFlash2 Q8_0 draft model, flash attention on, unified KV, one parallel slot, mlock load mode, lazy mode off, and `-ngl 99`.

## Measurement method

The short benchmark used streaming OpenAI-compatible chat requests at temperature 0:

- `short`: count from 1 to 50, maximum 128 generated tokens.
- `code`: write a dynamic-programming Fibonacci function, maximum 256 generated tokens.
- `digits`: print 200 digits of pi, maximum 128 generated tokens.

Each prompt ran three times per configuration. TTFT is client wall time from sending the request until the first streamed content or reasoning token. The first short/code/digits run after each server start is reported separately as cold TTFT. The warm TTFT column below is the median of all three runs, so it can include the cold run when that run is the median.

The short benchmark did not use a full-context prompt. It measures behavior with the specified context capacity allocated. Long-input behavior was tested separately with an 86076-token recovery-code prompt.

## All 300K short-request results

Decode cells are short/code/digits in tok/s. TTFT cells are short/code/digits in ms. VRAM is used/total at startup.

| CPU MoE layers | Cache MiB | DFlash n | VRAM MiB | Decode tok/s | Median TTFT ms | Cold TTFT ms |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 8192 | 6 | 23943 / 24564 | 187.6 / 189.4 / 172.4 | 94 / 79 / 78 | 1032 / 203 / 172 |
| 25 | 8192 | 6 | 22592 / 24564 | 319.4 / 294.9 / 240.2 | 78 / 78 / 78 | 438 / 140 / 125 |
| 30 | 8192 | 6 | 20616 / 24564 | 318.3 / 283.4 / 242.1 | 78 / 93 / 94 | 484 / 172 / 141 |
| 35 | 8192 | 6 | 18533 / 24564 | 302.1 / 273.6 / 238.4 | 78 / 78 / 94 | 469 / 157 / 188 |
| 25 | 6144 | 6 | 20632 / 24564 | 320.8 / 282.1 / 236.9 | 79 / 79 / 79 | 422 / 141 / 141 |
| 25 | 10240 | 6 | 23968 / 24564 | 365.0 / 261.6 / 243.4 | 78 / 78 / 78 | 453 / 141 / 125 |
| 30 | 10240 | 6 | 22559 / 24564 | 368.4 / 259.8 / 240.9 | 94 / 78 / 78 | 593 / 156 / 140 |
| 30 | 12288 | 6 | 23900 / 24564 | 356.1 / 261.5 / 232.7 | 94 / 94 / 79 | 531 / 157 / 125 |
| 25 | 8192 | 4 | 22828 / 24564 | 277.3 / 267.8 / 232.5 | 93 / 79 / 78 | 437 / 140 / 125 |
| 25 | 8192 | 7 | 22790 / 24564 | 312.2 / 301.8 / 222.1 | 93 / 78 / 109 | 484 / 156 / 125 |
| 25 | 10240 | 4 | 24019 / 24564 | 245.7 / 217.6 / 223.6 | 93 / 94 / 93 | 547 / 156 / 141 |
| 25 | 10240 | 7 | 24064 / 24564 | 394.7 / 261.0 / 215.2 | 94 / 79 / 78 | 547 / 156 / 156 |

## All 600K short-request results

Decode cells are short/code/digits in tok/s. TTFT cells are short/code/digits in ms. VRAM is used/total at startup.

| CPU MoE layers | Cache MiB | DFlash n | VRAM MiB | Decode tok/s | Median TTFT ms | Cold TTFT ms |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 8192 | 6 | 24031 / 24564 | 299.0 / 282.8 / 223.8 | 94 / 94 / 110 | 453 / 141 / 141 |
| 30 | 8192 | 6 | 23103 / 24564 | 312.7 / 284.3 / 236.7 | 94 / 94 / 93 | 500 / 172 / 141 |
| 35 | 8192 | 6 | 21070 / 24564 | 299.4 / 268.6 / 234.5 | 93 / 94 / 78 | 532 / 156 / 187 |
| 25 | 6144 | 6 | 23188 / 24564 | 316.3 / 285.4 / 236.1 | 78 / 94 / 78 | 453 / 157 / 172 |
| 30 | 6144 | 6 | 21109 / 24564 | 312.3 / 260.3 / 225.6 | 78 / 78 / 110 | 500 / 172 / 188 |
| 30 | 10240 | 6 | 24017 / 24564 | 352.9 / 251.5 / 223.2 | 93 / 79 / 93 | 578 / 187 / 157 |
| 35 | 10240 | 6 | 23069 / 24564 | 360.7 / 296.1 / 228.3 | 94 / 94 / 94 | 578 / 187 / 141 |
| 35 | 10240 | 4 | 23083 / 24564 | 285.5 / 257.1 / 225.1 | 78 / 94 / 109 | 562 / 188 / 156 |
| 35 | 10240 | 7 | 23123 / 24564 | 382.4 / 303.5 / 213.2 | 78 / 94 / 94 | 578 / 188 / 141 |

## 86K actual-input validation

The prompt contained 86076 tokens. The recovery code `NEBULA-739184` was inserted at 60 percent of the archive, and the request asked for only that exact code. Each configuration below completed one cold streaming request.

| Configuration | TTFT s | Total s | Prefill tok/s | Decode tok/s | DFlash accepted/drafted | Recovery code |
|---|---:|---:|---:|---:|---:|---|
| 300K, 25 layers, 8192 MiB, n=6 | 55.297 | 55.578 | 1557.3 | 90.4 | 15 / 66 | Correct |
| 300K, 25 layers, 10240 MiB, n=6 | 56.797 | 57.172 | 1516.0 | 90.9 | 21 / 78 | Correct |
| 600K, 35 layers, 10240 MiB, n=6 | 80.719 | 81.110 | 1066.6 | 86.0 | 21 / 78 | Correct |

Only 86K actual-input behavior and retrieval were tested. No complete 300K-token or 600K-token input quality evaluation was performed, and this report does not establish quality at those full lengths. Main-weight and KV quantization remained unchanged throughout this parameter search.

## Selection rationale

For 300K, increasing the cache from 8192 to 10240 MiB at 25 layers improved the three-prompt short-decode geometric mean by only about 0.9 percent, while code decode fell from 294.9 to 261.6 tok/s. On the 86K prompt, TTFT increased by 1.500 seconds and prefill fell by 2.7 percent. The 8192 MiB configuration is therefore the more balanced choice.

For 600K, changing DFlash n from 6 to 7 improved the short-decode geometric mean by only about 0.3 percent, but digits decode fell by about 6.6 percent. Reducing n to 4 lowered all three decode results. n=6 is the balanced choice.

## Launchers

- `C:\Users\wangx\Desktop\启动Qwen4-300K-optimized.bat`
- `C:\Users\wangx\Desktop\启动Qwen4-600K-optimized.bat`

The launchers use the selected parameters, start the GPU proxy on port 8080 and the engine dashboard on port 8083, and write server logs to `F:\tmp\qwen4-300k-server.log` and `F:\tmp\qwen4-600k-server.log` respectively.

## Reproduction and evidence

Benchmark tools:

- `C:\Users\wangx\AppData\Local\Temp\qwen4-opt\run_server_bench.py`
- `C:\Users\wangx\AppData\Local\Temp\qwen4-opt\run_long_context.py`

Task output root:

`C:\Users\wangx\.kimi-code\sessions\wm_e5c35b2f-fde9-46dc-9e7d-3ec612bcd9f8\session_9d656d51-ea18-4ef6-a760-1e127c3b9c24\agents\main\tasks`

- `bash-t8r09lau\output.log`: 300K CPU MoE layer scan.
- `bash-xh7r10k9\output.log`: 300K expert-cache scan.
- `bash-iuo1cy2z\output.log`: 300K DFlash scan.
- `bash-sqmw0owm\output.log`: 600K CPU MoE layer scan.
- `bash-l98ecgpb\output.log`: 600K expert-cache scan.
- `bash-t807znwf\output.log`: 600K DFlash scan.
- `bash-gzcr7dhz\output.log`: all three 86K runs.

Each short benchmark directory contains `server.log` and `results.json`. The 86K evidence directories contain `prompt.txt`, `server.log`, and `result.json`:

- `C:\Users\wangx\AppData\Local\Temp\qwen4-long-300k-l25-c8192-n6-ttft-mdsc2r2z`
- `C:\Users\wangx\AppData\Local\Temp\qwen4-long-300k-l25-c10240-n6-ttft-lil9kuly`
- `C:\Users\wangx\AppData\Local\Temp\qwen4-long-600k-l35-c10240-n6-ttft-dql79wyw`
