### Time to first token, time per token, end to end (medians over the starts of a cell)

| Server | Prompt | Slots | Starts | TTFT cold (s) | TTFT warm (s) | Reused (warm) | TPOT cold (ms) | TPOT warm (ms) | E2E cold (s) | E2E warm (s) | Out tok/s per request (warm) | Total out tok/s | Cores used |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama.cpp Qwen3.5-0.8B Q4_K_M · `none`, repack (one copy) | 1056 tok | 1 | 1 | 5.15 | 2.83 | 52% | 19 | 20 | 6.4 | 4.1 | 51.0 | 22.0 | 1.85 |
| llama.cpp Qwen3.5-0.8B Q4_K_M · `mmap`, repack (production-like) | 1056 tok | 1 | 1 | 5.20 | 2.93 | 52% | 19 | 20 | 6.4 | 4.2 | 50.7 | 21.9 | 1.89 |
| llama.cpp Qwen3.5-0.8B Q4_K_M · `mmap+mlock`, no repack (smallest) | 1056 tok | 1 | 1 | 10.44 | 5.45 | 52% | 22 | 23 | 11.9 | 6.9 | 43.7 | 13.4 | 1.93 |
| llama.cpp Qwen3-0.6B Q4_K_M · `none`, repack (one copy) | 1041 tok | 1 | 1 | 5.59 | 0.46 | 98% | 27 | 27 | 7.3 | 2.2 | 37.2 | 38.4 | 1.75 |
| llama.cpp Qwen3-0.6B Q4_K_M · `mmap`, repack (production-like) | 1041 tok | 1 | 1 | 5.62 | 0.49 | 98% | 27 | 28 | 7.3 | 2.3 | 35.5 | 36.3 | 1.75 |
| llama.cpp Qwen3-0.6B Q4_K_M · `mmap+mlock`, no repack (smallest) | 1041 tok | 1 | 1 | 8.48 | 0.53 | 98% | 28 | 29 | 10.3 | 2.4 | 34.3 | 36.1 | 1.80 |

### Memory and CPU (medians over the starts of a cell; the pod limit is 1,024 MiB)

| Server | Prompt | Slots | Memory after load (MiB) | Peak (MiB) | Anon at end (MiB) | Mapped file at end (MiB) | Load (s) |
|---|---|---|---|---|---|---|---|
| llama.cpp Qwen3.5-0.8B Q4_K_M · `none`, repack (one copy) | 1056 tok | 1 | 1024 | 1024 | 941 | 73 | 0.8 |
| llama.cpp Qwen3.5-0.8B Q4_K_M · `mmap`, repack (production-like) | 1056 tok | 1 | 1024 | 1024 | 743 | 273 | 0.8 |
| llama.cpp Qwen3.5-0.8B Q4_K_M · `mmap+mlock`, no repack (smallest) | 1056 tok | 1 | 720 | 797 | 242 | 545 | 0.8 |
| llama.cpp Qwen3-0.6B Q4_K_M · `none`, repack (one copy) | 1041 tok | 1 | 1024 | 1024 | 645 | 368 | 0.5 |
| llama.cpp Qwen3-0.6B Q4_K_M · `mmap`, repack (production-like) | 1041 tok | 1 | 1024 | 1024 | 562 | 452 | 0.5 |
| llama.cpp Qwen3-0.6B Q4_K_M · `mmap+mlock`, no repack (smallest) | 1041 tok | 1 | 666 | 694 | 187 | 500 | 0.5 |

### Graphs

- `graphs/ttft.png`
- `graphs/tpot.png`
- `graphs/e2el.png`
- `graphs/memory.png`
- `graphs/reuse.png`
