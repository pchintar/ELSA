"""Fair native-SDPA vs ELSA comparison on identical ViT Q/K/V inputs.

Reports QKV preparation, attention-only latency/temporary memory, and one
complete attention-block latency. FP32 IEEE; no training or pretrained weights.
"""
from __future__ import annotations

import argparse
import gc
import os
import statistics

import torch
import torch.nn.functional as F
import timm

from elsa_twopass_clean import twopass_attention

MB = 1024**2

ELSA_FLAGS = (
    "ELSA_FUSE_SINGLE",
    "ELSA_ABSORB_RESCALE",
    "ELSA_MONOID_MERGE",
    "ELSA_ADAPT_CHUNK",
    "ELSA_REUSE_Q_AS_OUT",
)

MODES = {
    "native_sdpa": {},
    "elsa_original": {name: "0" for name in ELSA_FLAGS},
    "elsa_optimized": {
        "ELSA_FUSE_SINGLE": "1",
        "ELSA_ABSORB_RESCALE": "1",
        "ELSA_MONOID_MERGE": "1",
        "ELSA_ADAPT_CHUNK": "1",
        "ELSA_REUSE_Q_AS_OUT": "1",
    },
}


def configure(mode: str) -> None:
    # Explicitly reset every ELSA switch to avoid inheriting shell settings.
    settings = MODES[mode]
    for name in ELSA_FLAGS:
        os.environ[name] = settings.get(name, "0")
    # The default short-sequence FP32 kernel requests 136 KiB shared memory,
    # above the L40S per-CTA limit (99 KiB). Use the same tiled IEEE kernel
    # route for both ELSA ablations; this changes tiling, not attention math.
    os.environ["ELSA_IEEE_TILED_SHORT"] = "1"
    os.environ["ELSA_CHUNK_BUDGET_BYTES"] = str(8 * MB)


def prepare_qkv(attn: torch.nn.Module, x: torch.Tensor):
    b, n, _ = x.shape
    h = int(attn.num_heads)
    d = int(attn.head_dim)
    qkv = (
        attn.qkv(x)
        .reshape(b, n, 3, h, d)
        .permute(2, 0, 3, 1, 4)
        .contiguous()
    )
    q, k, v = qkv.unbind(0)
    q = attn.q_norm(q)
    k = attn.k_norm(k)
    return q, k, v


def native_attention(q, k, v, attn):
    scale = getattr(attn, "scale", None)
    return F.scaled_dot_product_attention(
        q, k, v, dropout_p=0.0, is_causal=False, scale=scale
    )


def elsa_attention(q, k, v):
    return twopass_attention(q, k, v, input_precision="ieee")


def finish_block(y, attn, b: int, n: int):
    y = y.transpose(1, 2).reshape(b, n, -1)
    if hasattr(attn, "norm"):
        y = attn.norm(y)
    y = attn.proj(y)
    y = attn.proj_drop(y)
    return y


def block_forward(attn, x, mode: str):
    b, n, _ = x.shape
    q, k, v = prepare_qkv(attn, x)
    if mode == "native_sdpa":
        y = native_attention(q, k, v, attn)
    else:
        y = elsa_attention(q, k, v)
    return finish_block(y, attn, b, n)


def median_event_ms(fn, repeats: int) -> float:
    values = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end))
        del result
    return statistics.median(values)


def measure_qkv_ms(attn, x, repeats: int) -> float:
    for _ in range(3):
        result = prepare_qkv(attn, x)
        torch.cuda.synchronize()
        del result
    return median_event_ms(lambda: prepare_qkv(attn, x), repeats)


def measure_attention(attn, q, k, v, mode: str, repeats: int):
    if mode == "native_sdpa":
        fn = lambda q_in: native_attention(q_in, k, v, attn)
    else:
        fn = lambda q_in: elsa_attention(q_in, k, v)

    # Warm up/compile.
    for _ in range(3):
        q_in = q.clone()
        out = fn(q_in)
        torch.cuda.synchronize()
        del q_in, out

    # Peak temporary memory, with identical Q/K/V resident for every method.
    gc.collect()
    torch.cuda.empty_cache()
    q_in = q.clone()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    base_reserved = torch.cuda.memory_reserved()
    out = fn(q_in)
    torch.cuda.synchronize()
    peak_alloc_delta = (torch.cuda.max_memory_allocated() - base_alloc) / MB
    peak_reserved_delta = (torch.cuda.max_memory_reserved() - base_reserved) / MB
    del q_in, out

    # Q clone is deliberately outside the timed region. It gives each call the
    # same pristine Q even when the optimized ELSA path reuses Q as output.
    def one_call():
        q_in = q.clone()
        out = fn(q_in)
        return out

    # Keep clone outside the event interval by recording the start afterwards.
    times = []
    for _ in range(repeats):
        q_in = q.clone()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn(q_in)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
        del q_in, out

    return statistics.median(times), peak_alloc_delta, peak_reserved_delta


def graph_median_ms(fn, x, warmup: int, repeats: int) -> float:
    static_x = x.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.inference_mode():
        for _ in range(3):
            fn(static_x)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode():
        with torch.cuda.graph(graph):
            static_y = fn(static_x)

    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()

    values = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end))

    result = statistics.median(values)
    del graph, static_y, static_x, stream
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    parser.add_argument("--image-size", nargs="+", type=int, default=[224, 512, 1024])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--graph-warmup", type=int, default=5)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(1234)

    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | FP32 IEEE")
    print("Native SDPA uses PyTorch's default backend selection; TF32 disabled.")
    print("ELSA ablations share the L40S-compatible tiled IEEE path; only optimization flags differ.")
    print("image,tokens,qkv_prep_ms,mode,attention_ms,peak_alloc_delta_MiB,"
          "peak_reserved_delta_MiB,attention_block_graph_ms,max_abs")

    for image_size in args.image_size:
        model = timm.create_model(args.model, pretrained=False).eval()
        patch = model.patch_embed.patch_size
        if isinstance(patch, int):
            patch = (patch, patch)
        grid_h, grid_w = image_size // int(patch[0]), image_size // int(patch[1])
        tokens = grid_h * grid_w + int(getattr(model, "num_prefix_tokens", 1))

        attn = model.blocks[0].attn.eval().to("cuda", dtype=torch.float32)
        if int(attn.head_dim) != 64:
            raise SystemExit(f"Expected head_dim=64, got {attn.head_dim}")
        dim = int(attn.qkv.in_features)
        x = torch.randn(args.batch, tokens, dim, device="cuda", dtype=torch.float32)

        qkv_ms = measure_qkv_ms(attn, x, args.repeats)
        q, k, v = prepare_qkv(attn, x)
        torch.cuda.synchronize()

        configure("native_sdpa")
        ref_attn = native_attention(q, k, v, attn)
        ref_block = block_forward(attn, x, "native_sdpa")
        timm_block = attn(x)
        torch.testing.assert_close(ref_block, timm_block, atol=2e-4, rtol=2e-4)

        for mode in ("native_sdpa", "elsa_original", "elsa_optimized"):
            configure(mode)
            if mode == "native_sdpa":
                out = native_attention(q, k, v, attn)
            else:
                out = elsa_attention(q.clone(), k, v)
            torch.cuda.synchronize()
            max_abs = (out - ref_attn).abs().max().item()
            torch.testing.assert_close(out, ref_attn, atol=2e-4, rtol=2e-4)
            del out

            attn_ms, alloc_delta, reserved_delta = measure_attention(
                attn, q, k, v, mode, args.repeats
            )
            block_ms = graph_median_ms(
                lambda inp: block_forward(attn, inp, mode),
                x,
                args.graph_warmup,
                args.repeats,
            )
            print(
                f"{image_size},{tokens},{qkv_ms:.6f},{mode},{attn_ms:.6f},"
                f"{alloc_delta:.3f},{reserved_delta:.3f},{block_ms:.6f},{max_abs:.3e}",
                flush=True,
            )

        del q, k, v, ref_attn, ref_block, timm_block, attn, model, x
        gc.collect()
        torch.cuda.empty_cache()

    print("FAIR_SDPA_ELSA_DONE")


if __name__ == "__main__":
    main()
