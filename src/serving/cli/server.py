import argparse
import os

import uvicorn

from weaveinfer.core.config import POLICIES


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Launch WeaveInfer as a local service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", default=None)
    p.add_argument("--model-revision", default=None)
    p.add_argument("--policy", choices=POLICIES, default=None)
    p.add_argument("--attention", choices=["blockwise", "materialized", "triton", "flashinfer"], default=None)
    p.add_argument("--trace-dir", default=None)
    p.add_argument("--token-budget", type=int, default=None)
    p.add_argument("--prefill-chunk-size", type=int, default=None)
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--num-blocks", type=int, default=None)
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument("--max-num-seqs", type=int, default=None)
    p.add_argument("--prefix-cache", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--prefix-cache-max-entries", type=int, default=None)
    p.add_argument("--policy-window", type=int)
    p.add_argument("--policy-min-dwell", type=int)
    p.add_argument("--ttft-slo-ms", type=float)
    p.add_argument("--itl-slo-ms", type=float)
    p.add_argument("--cost-microbench", action=argparse.BooleanOptionalAction, default=None,
                   help="Measure local CUDA memory copy and matrix multiplication rates at startup")
    p.add_argument("--profile-kernels", action=argparse.BooleanOptionalAction, default=None,
                   help="Trace CUDA kernels per forward step. Use only in separate profiling runs.")
    p.add_argument("--cost-profile", help="Calibrate from a compatible engine trace directory")
    p.add_argument("--hybrid-state-backend", choices=["reference", "pool"])
    p.add_argument("--hybrid-state-slots", type=int)
    p.add_argument("--hybrid-cache-budget-mib", type=int)
    p.add_argument("--checkpoint-policy", choices=["adaptive", "fixed"])
    p.add_argument("--checkpoint-slots", type=int)
    p.add_argument("--checkpoint-interval", type=int)
    p.add_argument("--cold-slots", type=int, help="Pinned CPU snapshot capacity for pooled hybrid models")
    p.add_argument("--cold-dtype", choices=("fp32", "bf16", "int8"),
                   help="FP32 by default. BF16 and INT8 are lossy and can change generated tokens.")
    p.add_argument("--cold-prefetch", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--hybrid-kernels", action=argparse.BooleanOptionalAction, default=None,
                   help="Use direct-slot Triton kernels for pooled hybrid models")
    p.add_argument("--packed-prefill", action=argparse.BooleanOptionalAction, default=None,
                   help="Use ragged slot-indexed Triton prefill for pooled Qwen3.5 hybrid kernels")
    p.add_argument("--packed-numerics", choices=("auto", "grouped", "fast"),
                   help="Qwen3.5 packed prefill arithmetic. Auto groups 4B by shape and uses Triton on 9B.")
    p.add_argument("--selective-lm-head", action=argparse.BooleanOptionalAction, default=None,
                   help="Project only rows that produce new tokens")
    p.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--batched-decode", action=argparse.BooleanOptionalAction, default=None,
                   help="Batch cached Qwen3.5 rows on the CUDA Triton backend")
    return p


def apply_args(args: argparse.Namespace) -> None:
    if args.model:
        os.environ["WEAVEINFER_MODEL"] = args.model
    if args.model_revision:
        os.environ["WEAVEINFER_MODEL_REVISION"] = args.model_revision
    if args.policy:
        os.environ["WEAVEINFER_SCHEDULER_POLICY"] = args.policy
    if args.attention:
        os.environ["WEAVEINFER_ATTENTION_BACKEND"] = args.attention
    if args.trace_dir:
        os.environ["WEAVEINFER_TRACE_DIR"] = args.trace_dir
    for argument, environment in (
        ("policy_window", "WEAVEINFER_POLICY_WINDOW"),
        ("policy_min_dwell", "WEAVEINFER_POLICY_MIN_DWELL"),
        ("ttft_slo_ms", "WEAVEINFER_TTFT_SLO_MS"),
        ("itl_slo_ms", "WEAVEINFER_ITL_SLO_MS"),
        ("cost_profile", "WEAVEINFER_COST_PROFILE"),
        ("hybrid_state_backend", "WEAVEINFER_HYBRID_STATE_BACKEND"),
        ("hybrid_state_slots", "WEAVEINFER_HYBRID_STATE_SLOTS"),
        ("hybrid_cache_budget_mib", "WEAVEINFER_HYBRID_CACHE_BUDGET_MIB"),
        ("checkpoint_policy", "WEAVEINFER_CHECKPOINT_POLICY"),
        ("checkpoint_slots", "WEAVEINFER_CHECKPOINT_SLOTS"),
        ("cold_slots", "WEAVEINFER_COLD_SLOTS"),
        ("cold_dtype", "WEAVEINFER_COLD_DTYPE"),
        ("packed_numerics", "WEAVEINFER_PACKED_NUMERICS"),
        ("checkpoint_interval", "WEAVEINFER_CHECKPOINT_INTERVAL"),
        ("token_budget", "WEAVEINFER_MAX_NUM_BATCHED_TOKENS"),
        ("prefill_chunk_size", "WEAVEINFER_PREFILL_CHUNK_SIZE"),
        ("block_size", "WEAVEINFER_KV_BLOCK_SIZE"),
        ("num_blocks", "WEAVEINFER_KV_NUM_BLOCKS"),
        ("max_model_len", "WEAVEINFER_MAX_MODEL_LEN"),
        ("max_num_seqs", "WEAVEINFER_MAX_NUM_SEQS"),
        ("prefix_cache_max_entries", "WEAVEINFER_PREFIX_CACHE_MAX_ENTRIES"),
    ):
        value = getattr(args, argument)
        if value is not None:
            os.environ[environment] = str(value)
    if args.prefix_cache is not None:
        os.environ["WEAVEINFER_PREFIX_CACHE"] = str(args.prefix_cache).lower()
    for option in ("hybrid_kernels", "packed_prefill", "selective_lm_head", "cold_prefetch", "profile_kernels"):
        value = getattr(args, option)
        if value is not None:
            os.environ[f"WEAVEINFER_{option.upper()}"] = str(value).lower()
    if args.cost_microbench is not None:
        os.environ["WEAVEINFER_COST_MICROBENCH"] = str(args.cost_microbench).lower()
    if args.batched_decode is not None:
        os.environ["WEAVEINFER_BATCHED_DECODE"] = str(args.batched_decode).lower()
    if args.cuda_graph is not None:
        os.environ["WEAVEINFER_CUDA_GRAPH"] = str(args.cuda_graph).lower()


def main():
    args = build_parser().parse_args()
    apply_args(args)
    uvicorn.run("weaveinfer.serving.api.server:app", host=args.host, port=args.port, reload=False, workers=1)


if __name__ == "__main__":
    main()
