Requests use the server's model template and set `enable_thinking=false`.

### Time to first token, time per token, end to end (medians from complete starts)

| Server | Prompt | Slots | Starts | TTFT cold (s) | TTFT warm (s) | Reused (warm) | TPOT cold (ms) | TPOT warm (ms) | E2E cold (s) | E2E warm (s) | Decode tok/s (all waves) | Total out tok/s | Cores used |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 290 tok | 1 | 3 | 1.91 | 1.81 | 0% | 39 | 39 | 4.3 | 4.3 | 25.5 | 14.4 | 1.95 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 290 tok | 2 | 1 | 4.66 | 0.75 | 84% | 36 | 49 | 6.9 | 3.8 | 20.4 | 22.9 | 1.96 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 290 tok | 4 | 1 | 2.25 | 2.37 | 91% | 90 | 89 | 7.9 | 8.0 | 11.1 | 31.8 | 1.98 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1058 tok | 1 | 3 | 6.86 | 3.38 | 52% | 43 | 40 | 9.5 | 5.9 | 24.5 | 8.8 | 1.96 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1058 tok | 2 | 1 | 6.47 | 3.25 | 75% | 56 | 52 | 10.0 | 6.6 | 18.6 | 16.5 | 1.98 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | – (1024 prefix, 1 incomplete, 1 OOM) | 4 | 1 | – | – | – | – | – | – | – | – | – | – |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2082 tok | 1 | 3 | 14.01 | 3.68 | 75% | 43 | 44 | 16.7 | 6.4 | 23.1 | 6.4 | 1.97 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2082 tok | 2 | 1 | 12.63 | 3.66 | 87% | 55 | 55 | 16.1 | 7.1 | 18.1 | 12.6 | 1.98 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | – (2048 prefix, 1 incomplete, 1 OOM) | 4 | 1 | – | – | – | – | – | – | – | – | – | – |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 290 tok | 1 | 1 | 3.47 | 1.04 | 72% | 46 | 46 | 6.4 | 3.9 | 21.6 | 13.2 | 1.90 |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 1058 tok | 1 | 1 | 12.06 | 1.53 | 88% | 40 | 41 | 14.6 | 4.1 | 24.7 | 8.3 | 1.91 |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 2082 tok | 1 | 1 | 24.50 | 3.08 | 89% | 42 | 40 | 27.2 | 5.6 | 25.1 | 5.0 | 1.92 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 290 tok | 1 | 3 | 3.51 | 1.03 | 72% | 45 | 45 | 6.4 | 3.9 | 22.1 | 13.3 | 1.91 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 290 tok | 2 | 1 | 4.78 | 1.51 | 88% | 82 | 75 | 10.0 | 6.2 | 13.4 | 16.5 | 1.93 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 290 tok | 4 | 1 | 8.32 | 1.78 | 88% | 105 | 106 | 14.9 | 8.8 | 9.4 | 23.1 | 1.95 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1058 tok | 1 | 3 | 13.67 | 1.79 | 88% | 48 | 48 | 16.7 | 4.7 | 20.9 | 7.2 | 1.92 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1058 tok | 2 | 1 | 12.73 | 0.81 | 97% | 70 | 70 | 17.1 | 5.2 | 14.4 | 13.6 | 1.92 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1058 tok | 4 | 1 | 13.75 | 1.98 | 97% | 112 | 110 | 20.8 | 8.8 | 9.0 | 19.8 | 1.94 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2082 tok | 1 | 3 | 28.58 | 3.47 | 89% | 50 | 49 | 31.7 | 6.6 | 20.3 | 4.2 | 1.91 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2082 tok | 2 | 1 | 26.23 | 0.90 | 98% | 73 | 74 | 30.8 | 5.7 | 13.7 | 9.0 | 1.92 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2082 tok | 4 | 1 | 27.76 | 2.17 | 98% | 114 | 117 | 35.0 | 9.5 | 8.6 | 14.2 | 1.94 |

### First-token latency and prefix reuse by wave

| Server | Prefix | Slots | Wave | Requests | Median TTFT (s) | Mean reused tokens per request |
|---|---|---|---|---|---|---|
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 256 | 1 | 1 | 3 | 1.907 | 0.0 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 256 | 1 | 2 | 3 | 1.773 | 0.0 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 256 | 1 | 3 | 3 | 1.853 | 0.0 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 256 | 2 | 1 | 2 | 4.657 | 0.0 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 256 | 2 | 2 | 2 | 0.733 | 243.5 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 256 | 2 | 3 | 2 | 0.766 | 243.5 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 256 | 4 | 1 | 4 | 2.248 | 198.8 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 256 | 4 | 2 | 4 | 2.359 | 198.8 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 256 | 4 | 3 | 4 | 2.374 | 198.8 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1024 | 1 | 1 | 3 | 6.865 | 0.0 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1024 | 1 | 2 | 3 | 3.372 | 546.0 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1024 | 1 | 3 | 3 | 3.390 | 546.0 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1024 | 2 | 1 | 2 | 6.466 | 516.5 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1024 | 2 | 2 | 2 | 3.262 | 789.5 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1024 | 2 | 3 | 2 | 3.238 | 789.5 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2048 | 1 | 1 | 3 | 14.011 | 0.0 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2048 | 1 | 2 | 3 | 3.684 | 1570.0 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2048 | 1 | 3 | 3 | 3.668 | 1570.0 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2048 | 2 | 1 | 2 | 12.627 | 1028.5 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2048 | 2 | 2 | 2 | 3.545 | 1813.5 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2048 | 2 | 3 | 2 | 3.764 | 1813.5 |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 256 | 1 | 1 | 1 | 3.469 | 0.0 |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 256 | 1 | 2 | 1 | 1.636 | 160.0 |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 256 | 1 | 3 | 1 | 0.445 | 256.0 |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 1024 | 1 | 1 | 1 | 12.055 | 0.0 |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 1024 | 1 | 2 | 1 | 2.621 | 832.0 |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 1024 | 1 | 3 | 1 | 0.435 | 1024.0 |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 2048 | 1 | 1 | 1 | 24.504 | 0.0 |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 2048 | 1 | 2 | 1 | 5.689 | 1664.0 |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 2048 | 1 | 3 | 1 | 0.480 | 2048.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 256 | 1 | 1 | 3 | 3.506 | 0.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 256 | 1 | 2 | 3 | 1.580 | 160.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 256 | 1 | 3 | 3 | 0.483 | 256.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 256 | 2 | 1 | 2 | 4.777 | 80.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 256 | 2 | 2 | 2 | 2.139 | 208.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 256 | 2 | 3 | 2 | 0.799 | 256.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 256 | 4 | 1 | 4 | 8.316 | 120.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 256 | 4 | 2 | 4 | 2.834 | 232.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 256 | 4 | 3 | 4 | 1.784 | 256.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1024 | 1 | 1 | 3 | 13.668 | 0.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1024 | 1 | 2 | 3 | 3.053 | 832.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1024 | 1 | 3 | 3 | 0.501 | 1024.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1024 | 2 | 1 | 2 | 12.732 | 512.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1024 | 2 | 2 | 2 | 0.796 | 1024.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1024 | 2 | 3 | 2 | 0.812 | 1024.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1024 | 4 | 1 | 4 | 13.749 | 768.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1024 | 4 | 2 | 4 | 1.982 | 1024.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1024 | 4 | 3 | 4 | 1.978 | 1024.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2048 | 1 | 1 | 3 | 28.580 | 0.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2048 | 1 | 2 | 3 | 6.382 | 1664.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2048 | 1 | 3 | 3 | 0.595 | 2048.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2048 | 2 | 1 | 2 | 26.232 | 1024.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2048 | 2 | 2 | 2 | 1.001 | 2048.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2048 | 2 | 3 | 2 | 0.877 | 2048.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2048 | 4 | 1 | 4 | 27.761 | 1536.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2048 | 4 | 2 | 4 | 2.174 | 2048.0 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2048 | 4 | 3 | 4 | 2.228 | 2048.0 |

### Memory and CPU (medians from complete starts, pod limit 1,024 MiB)

| Server | Prompt | Slots | Memory after load (MiB) | Peak (MiB) | Anon at end (MiB) | Mapped file at end (MiB) | Load (s) |
|---|---|---|---|---|---|---|---|
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 290 tok | 1 | 642 | 704 | 189 | 508 | 1.2 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 290 tok | 2 | 662 | 966 | 450 | 508 | 1.2 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 290 tok | 4 | 705 | 994 | 464 | 508 | 1.2 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1058 tok | 1 | 647 | 750 | 235 | 508 | 1.2 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1058 tok | 2 | 667 | 925 | 409 | 508 | 1.2 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1024 prefix (incomplete) | 4 | – | – | – | – | – |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2082 tok | 1 | 653 | 759 | 244 | 508 | 1.2 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2082 tok | 2 | 674 | 939 | 422 | 508 | 1.2 |
| llama.cpp amd64 · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2048 prefix (incomplete) | 4 | – | – | – | – | – |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 290 tok | 1 | 580 | 917 | 402 | 508 | 1.2 |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 1058 tok | 1 | 580 | 945 | 430 | 508 | 0.8 |
| slm-engine amd64 · Qwen3.5-0.8B · F16 KV · 1 GiB | 2082 tok | 1 | 580 | 946 | 431 | 508 | 0.9 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 290 tok | 1 | 579 | 917 | 402 | 508 | 1.2 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 290 tok | 2 | 580 | 917 | 403 | 508 | 1.3 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 290 tok | 4 | 580 | 918 | 403 | 508 | 1.2 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1058 tok | 1 | 580 | 945 | 430 | 508 | 1.2 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1058 tok | 2 | 579 | 945 | 429 | 508 | 1.2 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 1058 tok | 4 | 579 | 945 | 430 | 508 | 0.9 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2082 tok | 1 | 579 | 946 | 431 | 508 | 1.2 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2082 tok | 2 | 580 | 944 | 430 | 508 | 1.2 |
| slm-engine amd64 · Qwen3.5-0.8B · Q4 KV · 1 GiB | 2082 tok | 4 | 579 | 946 | 431 | 508 | 0.9 |

### Charts

- [comparison](graphs/comparison.png)
- [memory](graphs/memory.png)
