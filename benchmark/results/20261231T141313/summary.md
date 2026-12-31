### Time to first token, time per token, end to end (medians over the starts of a cell)

| Server | Prompt | Slots | Starts | TTFT cold (s) | TTFT warm (s) | Reused (warm) | TPOT cold (ms) | TPOT warm (ms) | E2E cold (s) | E2E warm (s) | Out tok/s per request (warm) | Total out tok/s | Cores used |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slm-engine · scalar kernels · Qwen3.5-0.8B · 1 GiB | 286 tok | 1 | 1 | 32.16 | 17.40 | 45% | 215 | 225 | 45.7 | 31.5 | 4.5 | 3.0 | 1.92 |
| slm-engine · scalar kernels · Qwen3.5-0.8B · 1 GiB | 286 tok | 2 | 1 | 52.63 | 5.89 | 90% | 584 | 516 | 89.4 | 38.3 | 1.9 | 4.4 | 1.95 |
| slm-engine · scalar kernels · Qwen3.5-0.8B · 1 GiB | 1054 tok | 1 | 1 | 240.45 | 197.77 | 49% | 612 | 725 | 279.0 | 243.4 | 1.6 | 0.4 | 1.65 |
| slm-engine · scalar kernels · Qwen3.5-0.8B · 1 GiB | 1054 tok | 2 | 1 | 294.76 | 189.22 | 49% | 1361 | 786 | 380.5 | 278.2 | 1.3 | 0.6 | 1.86 |

### Memory and CPU (medians over the starts of a cell; the pod limit is 1,024 MiB)

| Server | Prompt | Slots | Memory after load (MiB) | Peak (MiB) | Anon at end (MiB) | Mapped file at end (MiB) | Load (s) |
|---|---|---|---|---|---|---|---|
| slm-engine · scalar kernels · Qwen3.5-0.8B · 1 GiB | 286 tok | 1 | 98 | 936 | 412 | 517 | 0.8 |
| slm-engine · scalar kernels · Qwen3.5-0.8B · 1 GiB | 286 tok | 2 | 98 | 938 | 414 | 517 | 0.5 |
| slm-engine · scalar kernels · Qwen3.5-0.8B · 1 GiB | 1054 tok | 1 | 98 | 953 | 428 | 517 | 0.8 |
| slm-engine · scalar kernels · Qwen3.5-0.8B · 1 GiB | 1054 tok | 2 | 98 | 791 | 464 | 321 | 3.8 |

### Control: caching off against a cold request with caching on (1,024-token prompt, 1 slot)

| Server | TTFT caching off (s) | TTFT cold, caching on (s) | TPOT off (ms) | TPOT cold on (ms) |
|---|---|---|---|---|
| slm-engine · scalar kernels · Qwen3.5-0.8B · 1 GiB | 299.50 | 240.45 | 638 | 612 |

### Graphs

- `graphs/ttft.png`
- `graphs/tpot.png`
- `graphs/e2el.png`
- `graphs/memory.png`
- `graphs/reuse.png`
