# FlexEngine Benchmark Results

**Generated from recorded files; no synthetic measurements inserted.**

| Run | Completed/Offered | TTFT P95 (ms) | Server ITL P95 (ms) | SLO Goodput (req/s) |
|---|---:|---:|---:|---:|
| w1_materialized_c1 | 24/24 | 83.18 | 61.10 | 0.16 |
| w1_materialized_c1_r2 | 24/24 | 69.10 | 63.65 | 0.15 |
| w1_materialized_c1_r3 | 24/24 | 71.00 | 60.25 | 0.16 |
| w1_materialized_c2 | 24/24 | 204.00 | 86.39 | 0.22 |
| w1_materialized_c2_r2 | 24/24 | 192.34 | 87.24 | 0.22 |
| w1_materialized_c2_r3 | 24/24 | 178.44 | 84.34 | 0.23 |
| w1_materialized_c4 | 24/24 | 449.23 | 127.52 | 0.28 |
| w1_materialized_c4_r2 | 24/24 | 384.43 | 146.20 | 0.26 |
| w1_materialized_c4_r3 | 24/24 | 457.98 | 175.24 | 0.17 |
| w1_materialized_c8 | 24/24 | 1064.15 | 216.03 | 0.00 |
| w1_materialized_c8_r2 | 24/24 | 928.45 | 210.07 | 0.00 |
| w1_materialized_c8_r3 | 24/24 | 914.41 | 211.18 | 0.00 |
| w1_blockwise_c4 | 24/24 | 2033.63 | 1244.26 | 0.00 |
| w1_blockwise_c4_r2 | 24/24 | 2924.62 | 1504.22 | 0.00 |
| w1_blockwise_c4_r3 | 24/24 | 2194.29 | 1464.35 | 0.00 |

## Cautions

- Compare only under matched model/precision/trace/seed/hardware.
- `server_token_itl_p95_ms` requires server requests.jsonl copied into the run folder.
- SSE event timing can differ from per-token latency; see README.
- 3–5 repeats are recommended for defensible statistics.
