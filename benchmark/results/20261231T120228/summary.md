### Time to first token, time per token, end to end (medians over the starts of a cell)

| Server | Prompt | Slots | Starts | TTFT cold (s) | TTFT warm (s) | Reused (warm) | TPOT cold (ms) | TPOT warm (ms) | E2E cold (s) | E2E warm (s) | Out tok/s per request (warm) | Total out tok/s | Cores used |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 288 tok | 1 | 2 | 2.45 | 2.77 | 0% | 21 | 21 | 3.8 | 4.1 | 46.7 | 21.9 | 1.88 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 288 tok | 2 | 2 | 2.86 | 3.24 | 46% | 42 | 43 | 5.5 | 6.0 | 23.2 | 30.0 | 1.90 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 288 tok | 4 | 2 | 3.30 | 3.62 | 92% | 83 | 83 | 8.6 | 8.8 | 12.1 | 42.0 | 1.94 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1056 tok | 1 | 2 | 10.69 | 5.18 | 52% | 23 | 23 | 12.2 | 6.7 | 42.9 | 13.9 | 1.92 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1056 tok | 2 | 2 | 10.23 | 5.39 | 62% | 44 | 43 | 13.0 | 8.1 | 23.2 | 18.4 | 1.94 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1056 tok (2 of 2 starts killed for memory) | 4 | 2 | 10.63 | – | – | 85 | – | 16.0 | – | – | – | – |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2080 tok | 1 | 2 | 20.42 | 5.25 | 75% | 24 | 24 | 21.9 | 6.8 | 41.6 | 13.4 | 1.91 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2080 tok | 2 | 2 | 20.27 | 5.54 | 87% | 46 | 46 | 23.2 | 8.4 | 21.7 | 21.8 | 1.93 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2080 tok (2 of 2 starts killed for memory) | 4 | 2 | 20.97 | – | – | 93 | – | 26.8 | – | – | – | – |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 288 tok | 1 | 2 | 1.30 | 1.59 | 0% | 16 | 19 | 2.3 | 2.8 | 52.0 | 32.3 | 1.83 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 288 tok | 2 | 2 | 1.50 | 1.80 | 46% | 37 | 38 | 3.8 | 4.2 | 26.4 | 42.7 | 1.86 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 288 tok | 4 | 2 | 1.84 | 2.06 | 92% | 39 | 39 | 4.3 | 4.5 | 25.7 | 78.5 | 1.86 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 1056 tok | 1 | 2 | 5.67 | 2.98 | 52% | 21 | 20 | 7.0 | 4.3 | 48.8 | 20.4 | 1.86 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 1056 tok | 2 | 2 | 5.81 | 3.17 | 75% | 40 | 40 | 8.3 | 5.7 | 25.1 | 31.8 | 1.90 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 1056 tok | 4 | 2 | 6.03 | 3.45 | 98% | 43 | 43 | 8.8 | 6.1 | 23.4 | 59.1 | 1.89 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 2080 tok | 1 | 2 | 11.55 | 3.19 | 75% | 23 | 23 | 13.0 | 4.7 | 43.4 | 19.3 | 1.89 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 2080 tok | 2 | 2 | 12.11 | 3.49 | 87% | 45 | 45 | 14.9 | 6.3 | 22.3 | 29.1 | 1.91 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 2080 tok | 4 | 2 | 12.60 | 3.91 | 99% | 51 | 51 | 15.8 | 7.1 | 19.8 | 51.9 | 1.92 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 279 tok | 1 | 2 | 1.77 | 0.26 | 92% | 16 | 18 | 2.8 | 1.4 | 55.3 | 54.0 | 1.67 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 279 tok | 2 | 2 | 2.04 | 0.50 | 92% | 32 | 33 | 4.0 | 2.6 | 30.1 | 64.4 | 1.81 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 279 tok | 4 | 2 | 2.39 | 0.99 | 92% | 64 | 79 | 6.4 | 5.9 | 13.5 | 47.1 | 1.91 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 1041 tok | 1 | 2 | 8.37 | 0.55 | 98% | 30 | 31 | 10.3 | 2.5 | 32.8 | 34.6 | 1.83 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 1041 tok | 2 | 2 | 8.71 | 0.89 | 98% | 51 | 50 | 11.9 | 4.0 | 20.1 | 44.2 | 1.87 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 1041 tok | 4 | 2 | 8.87 | 1.24 | 98% | 96 | 95 | 14.9 | 7.2 | 10.5 | 51.0 | 1.90 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 2058 tok | 1 | 2 | 18.42 | 0.80 | 99% | 41 | 41 | 21.0 | 3.4 | 24.3 | 25.5 | 1.83 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 2058 tok | 2 | 2 | 19.19 | 1.61 | 99% | 79 | 79 | 24.2 | 6.6 | 12.7 | 27.7 | 1.88 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 2058 tok | 4 | 2 | 19.25 | 1.77 | 99% | 141 | 140 | 28.1 | 10.5 | 7.1 | 35.1 | 1.90 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 279 tok | 1 | 2 | 1.06 | 0.19 | 92% | 14 | 15 | 1.9 | 1.1 | 67.9 | 66.8 | 1.64 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 279 tok | 2 | 2 | 1.26 | 0.41 | 92% | 28 | 30 | 3.0 | 2.3 | 33.4 | 72.6 | 1.77 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 279 tok | 4 | 2 | 1.45 | 0.75 | 92% | 40 | 55 | 3.9 | 4.3 | 18.9 | 67.5 | 1.92 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 1041 tok | 1 | 2 | 5.62 | 0.45 | 98% | 26 | 26 | 7.2 | 2.1 | 38.8 | 40.2 | 1.79 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 1041 tok | 2 | 2 | 5.81 | 0.85 | 98% | 48 | 48 | 8.8 | 3.9 | 20.8 | 45.6 | 1.84 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 1041 tok | 4 | 2 | 5.73 | 0.96 | 98% | 80 | 73 | 10.8 | 5.6 | 13.7 | 64.6 | 1.88 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 2058 tok | 1 | 2 | 12.97 | 0.77 | 99% | 38 | 39 | 15.4 | 3.2 | 25.4 | 26.9 | 1.80 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 2058 tok | 2 | 2 | 13.48 | 1.25 | 99% | 65 | 65 | 17.6 | 5.3 | 15.4 | 33.7 | 1.88 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 2058 tok | 4 | 2 | 13.55 | 1.49 | 99% | 119 | 119 | 21.0 | 9.0 | 8.4 | 41.5 | 1.91 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 279 tok | 1 | 1 | 1.75 | 0.20 | 92% | 53 | 54 | 5.1 | 3.6 | 18.4 | 24.1 | 1.94 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 279 tok | 2 | 1 | 1.89 | 0.34 | 92% | 60 | 62 | 5.7 | 4.3 | 16.1 | 40.7 | 1.94 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 279 tok | 4 | 1 | 2.28 | 0.81 | 92% | 70 | 69 | 6.7 | 5.2 | 14.4 | 67.8 | 1.94 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 1041 tok | 1 | 1 | 6.69 | 1.40 | 86% | 60 | 62 | 10.5 | 5.3 | 16.3 | 17.2 | 1.96 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 1041 tok | 2 | 1 | 7.74 | 2.09 | 86% | 71 | 83 | 12.2 | 7.3 | 12.2 | 25.1 | 1.96 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 1041 tok | 4 | 1 | 9.92 | 3.95 | 86% | 91 | 101 | 15.6 | 10.3 | 10.0 | 36.0 | 1.98 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 2058 tok | 1 | 1 | 14.18 | 1.54 | 93% | 66 | 67 | 18.3 | 5.8 | 14.9 | 15.8 | 1.95 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 2058 tok | 2 | 1 | 15.92 | 2.29 | 93% | 90 | 96 | 21.6 | 8.4 | 10.6 | 21.8 | 1.97 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 2058 tok | 4 | 1 | 18.00 | 5.28 | 93% | 118 | 122 | 25.4 | 12.8 | 8.2 | 29.1 | 1.98 |

### Memory and CPU (medians over the starts of a cell; the pod limit is 1,024 MiB)

| Server | Prompt | Slots | Memory after load (MiB) | Peak (MiB) | Anon at end (MiB) | Mapped file at end (MiB) | Load (s) |
|---|---|---|---|---|---|---|---|
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 288 tok | 1 | 710 | 762 | 208 | 545 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 288 tok | 2 | 732 | 971 | 415 | 546 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 288 tok | 4 | 776 | 1024 | 483 | 518 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1056 tok | 1 | 717 | 797 | 243 | 545 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1056 tok | 2 | 740 | 986 | 418 | 557 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 1056 tok | 4 | – | – | – | – | – |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2080 tok | 1 | 725 | 817 | 250 | 557 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2080 tok | 2 | 747 | 989 | 422 | 557 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2080 tok | 4 | – | – | – | – | – |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 288 tok | 1 | 1405 | 1459 | 903 | 545 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 288 tok | 2 | 1431 | 1669 | 1113 | 546 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 288 tok | 4 | 1471 | 1915 | 1358 | 546 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 1056 tok | 1 | 1415 | 1496 | 940 | 545 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 1056 tok | 2 | 1439 | 1747 | 1191 | 546 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 1056 tok | 4 | 1478 | 2131 | 1574 | 546 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 2080 tok | 1 | 1424 | 1501 | 947 | 545 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 2080 tok | 2 | 1444 | 1772 | 1210 | 551 | 0.8 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 2080 tok | 4 | 1485 | 2186 | 1618 | 557 | 0.8 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 279 tok | 1 | 620 | 644 | 137 | 499 | 0.6 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 279 tok | 2 | 621 | 691 | 182 | 500 | 0.6 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 279 tok | 4 | 637 | 732 | 207 | 500 | 0.5 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 1041 tok | 1 | 666 | 698 | 189 | 500 | 0.5 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 1041 tok | 2 | 667 | 767 | 257 | 500 | 0.5 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 1041 tok | 4 | 682 | 797 | 276 | 511 | 0.5 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 2058 tok | 1 | 728 | 767 | 248 | 500 | 0.5 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 2058 tok | 2 | 729 | 898 | 376 | 511 | 0.5 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 2058 tok | 4 | 744 | 918 | 396 | 511 | 0.5 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 279 tok | 1 | 1078 | 1099 | 591 | 500 | 0.5 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 279 tok | 2 | 1079 | 1146 | 637 | 500 | 0.5 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 279 tok | 4 | 1095 | 1188 | 662 | 500 | 0.6 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 1041 tok | 1 | 1125 | 1154 | 647 | 500 | 0.6 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 1041 tok | 2 | 1124 | 1286 | 777 | 500 | 0.5 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 1041 tok | 4 | 1139 | 1564 | 1054 | 500 | 0.5 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 2058 tok | 1 | 1188 | 1215 | 707 | 500 | 0.5 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 2058 tok | 2 | 1187 | 1476 | 955 | 511 | 0.6 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 2058 tok | 4 | 1202 | 1990 | 1468 | 511 | 0.5 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 279 tok | 1 | 6144 | 6144 | 5038 | 764 | 47.9 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 279 tok | 2 | 6144 | 6144 | 5028 | 1005 | 53.5 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 279 tok | 4 | 6144 | 6144 | 5041 | 997 | 55.1 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 1041 tok | 1 | 6144 | 6144 | 5027 | 151 | 50.5 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 1041 tok | 2 | 6144 | 6144 | 5048 | 922 | 57.2 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 1041 tok | 4 | 6143 | 6144 | 5032 | 948 | 55.3 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 2058 tok | 1 | 6140 | 6144 | 5047 | 929 | 53.4 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 2058 tok | 2 | 6144 | 6144 | 5046 | 928 | 54.3 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 2058 tok | 4 | 6144 | 6144 | 5047 | 932 | 55.3 |

### Control: caching off against a cold request with caching on (1,024-token prompt, 1 slot)

| Server | TTFT caching off (s) | TTFT cold, caching on (s) | TPOT off (ms) | TPOT cold on (ms) |
|---|---|---|---|---|
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 10.27 | 10.69 | 24 | 23 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 5.77 | 5.67 | 20 | 21 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 8.71 | 8.37 | 28 | 30 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 5.71 | 5.62 | 25 | 26 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 6.66 | 6.69 | 58 | 60 |

### Cache capacity: K distinct 1,024-token prompts asked twice, 1 slot (second pass)

| Server | K | Prompts | Reused (pass 1) | Reused (pass 2) | TTFT pass 2 (s) |
|---|---|---|---|---|---|
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 2 | 1054 tok | 0% | 0% | 11.28 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 4 | 1054 tok | 0% | 0% | 10.49 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 8 | 1054 tok | 0% | 0% | 10.39 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 2 | 1054 tok | 0% | 51% | 2.98 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 4 | 1054 tok | 0% | 51% | 2.97 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB | 8 | 1054 tok | 0% | 51% | 2.95 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 2 | 1036 tok | 0% | 98% | 0.47 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 4 | 1031 tok | 0% | 0% | 8.43 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 8 | 1031 tok | 0% | 0% | 8.63 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 2 | 1036 tok | 0% | 98% | 0.48 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 4 | 1031 tok | 0% | 98% | 0.45 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB | 8 | 1031 tok | 0% | 98% | 0.45 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 2 | 1036 tok | 0% | 86% | 1.28 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 4 | 1031 tok | 0% | 87% | 1.27 |
| vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB | 8 | 1031 tok | 0% | 87% | 1.28 |

### Key/value cache type (2,048-token prompt, 1 slot; the same prompts go to every type, answers are greedy)

| Server | KV type | Peak (MiB) | TPOT warm (ms) | Reused (warm) | Same answer as f16 |
|---|---|---|---|---|---|
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | f16 | 826 | 27 | 75% | 3 of 3 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | q4_0 | 810 | 25 | 75% | 0 of 3 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | q8_0 | 814 | 25 | 75% | 3 of 3 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | f16 | 885 | 49 | 99% | 3 of 3 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | q4_0 | 708 | 41 | 99% | 0 of 3 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | q8_0 | 767 | 43 | 99% | 0 of 3 |

### Reuse granularity: llama.cpp's ubatch (1,024-token prompt, 1 slot)

| Server | ubatch | Re-read on a warm request (tokens) | TTFT cold (s) | TTFT warm (s) | Prompt read cold (tok/s) |
|---|---|---|---|---|---|
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 64 | 68 of 1056 | 10.38 | 0.76 | 102 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 128 | 132 of 1056 | 10.20 | 1.41 | 103 |
| llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB | 512 | 512 of 1056 | 10.15 | 5.19 | 104 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 64 | 23 of 1041 | 8.50 | 0.48 | 122 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 128 | 23 of 1041 | 8.49 | 0.52 | 123 |
| llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB | 512 | 23 of 1041 | 8.47 | 0.51 | 123 |

### Graphs

- `graphs/ttft.png`
- `graphs/tpot.png`
- `graphs/e2el.png`
- `graphs/memory.png`
- `graphs/reuse.png`
