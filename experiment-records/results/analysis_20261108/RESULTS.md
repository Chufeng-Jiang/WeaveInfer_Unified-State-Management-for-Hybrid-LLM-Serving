# FlexEngine Benchmark Results

**Generated from recorded files; no synthetic measurements inserted.**

| Run | Completed/Offered | TTFT P95 (ms) | Server ITL P95 (ms) | SLO Goodput (req/s) |
|---|---:|---:|---:|---:|
| w1_materialized_c1 | 24/24 | 83.18 | 61.10 | 0.16 |
| w1_materialized_c2 | 24/24 | 204.00 | 86.39 | 0.22 |
| w1_materialized_c4 | 24/24 | 449.23 | 127.52 | 0.28 |
| w1_materialized_c8 | 24/24 | 1064.15 | 216.03 | 0.00 |
| w1_blockwise_c4 | 24/24 | 2033.63 | 1244.26 | 0.00 |

## Cautions

- Compare only under matched model/precision/trace/seed/hardware.
- `server_token_itl_p95_ms` requires server requests.jsonl copied into the run folder.
- SSE event timing can differ from per-token latency; see README.
- 3–5 repeats are recommended for defensible statistics.
