"""Full ViT inference benchmark with allocated AND reserved CUDA memory.

Measures native timm SDPA and optimized ELSA sequentially, so both model
weight copies are never resident on the GPU at the same time. FP32/IEEE only:
this is the path used by the current ELSA optimizations.
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import timm
from elsa_twopass_clean import patch_timm_attention

MB = 1024**2


def set_input_size(model: torch.nn.Module, image_size: int) -> None:
    if not hasattr(model, "set_input_size"):
        return
    try:
        model.set_input_size(img_size=(image_size, image_size))
    except TypeError:
        pass


def token_count(model: torch.nn.Module, image_size: int) -> int:
    patch_embed = model.patch_embed
    grid = getattr(patch_embed, "grid_size", None)
    if grid is None:
        patch = getattr(patch_embed, "patch_size", 16)
        if isinstance(patch, int):
            patch = (patch, patch)
        grid = (image_size // int(patch[0]), image_size // int(patch[1]))
    return int(grid[0]) * int(grid[1]) + int(getattr(model, "num_prefix_tokens", 1))


def peak_memory(model: torch.nn.Module, x: torch.Tensor) -> tuple[float, float, float, float]:
    # Warm up/compile first; measure a clean allocator peak on the next forward.
    with torch.inference_mode():
        y = model(x)
    torch.cuda.synchronize()
    del y
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    base_alloc = torch.cuda.memory_allocated()
    base_reserved = torch.cuda.memory_reserved()
    with torch.inference_mode():
        y = model(x)
    torch.cuda.synchronize()
    peak_alloc = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    del y
    torch.cuda.synchronize()

    return (
        peak_alloc / MB,
        peak_reserved / MB,
        (peak_alloc - base_alloc) / MB,
        (peak_reserved - base_reserved) / MB,
    )


def graph_min_ms(model: torch.nn.Module, x: torch.Tensor, *, warmup: int, iters: int) -> float:
    static_x = x.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.inference_mode():
        for _ in range(5):
            model(static_x)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode():
        with torch.cuda.graph(graph):
            model(static_x)
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))

    result = min(times)
    del graph, static_x, stream
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    return result


def eager_min_ms(model: torch.nn.Module, x: torch.Tensor, *, warmup: int, iters: int) -> float:
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
    torch.cuda.synchronize()
    times = []
    with torch.inference_mode():
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            model(x)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
    return min(times)


def output_cpu(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        return model(x).float().cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    parser.add_argument("--image-size", type=int, nargs="+", default=[224, 512, 1024])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--default-k-partition", action="store_true",
                        help="use ELSA's normal K partitioning instead of one K partition")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # Enable exactly the optimized FP32 inference path being validated.
    for name in (
        "ELSA_FUSE_SINGLE",
        "ELSA_ABSORB_RESCALE",
        "ELSA_MONOID_MERGE",
        "ELSA_ADAPT_CHUNK",
        "ELSA_REUSE_Q_AS_OUT",
        "ELSA_IEEE_TILED_SHORT",
    ):
        import os
        os.environ[name] = "1"

    print(f"GPU: {torch.cuda.get_device_name(0)} | FP32 IEEE | batch={args.batch}")
    print("ELSA flags: fusion/absorb/monoid/adaptive-chunk/Q-reuse/IEEE-tiled = ON")
    print(
        "image,tokens,mode,latency_ms,peak_allocated_MiB,peak_reserved_MiB,"
        "incremental_allocated_MiB,incremental_reserved_MiB,max_abs"
    )

    for image_size in args.image_size:
        torch.manual_seed(1234 + image_size)
        template = timm.create_model(args.model, pretrained=False).eval()
        set_input_size(template, image_size)
        tokens = token_count(template, image_size)
        head_dim = int(template.blocks[0].attn.head_dim)
        if head_dim != 64:
            raise SystemExit(f"Current optimized path expects head_dim=64; got {head_dim}")

        block_n = None if args.default_k_partition else math.ceil(tokens / 64) * 64
        elsa_kwargs = {"input_precision": "ieee"}
        if block_n is not None:
            elsa_kwargs["block_n"] = block_n

        x = torch.randn(args.batch, 3, image_size, image_size, device="cuda", dtype=torch.float32)

        # Baseline first; only one ViT's weights are on the GPU at a time.
        base = copy.deepcopy(template).eval().to("cuda", dtype=torch.float32)
        base_mem = peak_memory(base, x)
        base_out = output_cpu(base, x)
        try:
            base_ms = graph_min_ms(base, x, warmup=args.warmup, iters=args.iters)
            timing_mode = "cuda_graph"
        except Exception as exc:
            print(f"# CUDA graph fallback for this image size: {type(exc).__name__}: {exc}")
            base_ms = eager_min_ms(base, x, warmup=args.warmup, iters=args.iters)
            timing_mode = "eager_min"
        del base
        gc.collect()
        torch.cuda.empty_cache()

        # Patch and measure ELSA only after baseline weights have left the GPU.
        elsa = copy.deepcopy(template).eval()
        report = patch_timm_attention(elsa, elsa_kwargs=elsa_kwargs)
        elsa = elsa.to("cuda", dtype=torch.float32)
        if report.vit_attention == 0:
            raise RuntimeError("No ViT attention blocks were patched")

        elsa_mem = peak_memory(elsa, x)
        elsa_out = output_cpu(elsa, x)
        max_abs = (elsa_out - base_out).abs().max().item()
        torch.testing.assert_close(elsa_out, base_out, atol=2e-4, rtol=2e-4)

        try:
            elsa_ms = graph_min_ms(elsa, x, warmup=args.warmup, iters=args.iters)
        except Exception as exc:
            if timing_mode == "cuda_graph":
                print(f"# ELSA CUDA graph fallback; rerunning both eager: {type(exc).__name__}: {exc}")
                base = copy.deepcopy(template).eval().to("cuda", dtype=torch.float32)
                base_ms = eager_min_ms(base, x, warmup=args.warmup, iters=args.iters)
                del base
                gc.collect()
                torch.cuda.empty_cache()
            elsa_ms = eager_min_ms(elsa, x, warmup=args.warmup, iters=args.iters)
            timing_mode = "eager_min"

        print(
            f"{image_size},{tokens},{timing_mode},"
            f"{elsa_ms:.6f},"
            f"{elsa_mem[0]:.3f},{elsa_mem[1]:.3f},{elsa_mem[2]:.3f},{elsa_mem[3]:.3f},"
            f"{max_abs:.6g}",
            flush=True,
        )
        print(
            f"# baseline {image_size}: {base_ms:.6f} ms | alloc peak/delta "
            f"{base_mem[0]:.3f}/{base_mem[2]:.3f} MiB | reserved peak/delta "
            f"{base_mem[1]:.3f}/{base_mem[3]:.3f} MiB",
            flush=True,
        )
        print(
            f"# ELSA speedup={base_ms / elsa_ms:.4f}x | allocated peak ratio="
            f"{elsa_mem[0] / base_mem[0]:.4f} | reserved peak ratio="
            f"{elsa_mem[1] / base_mem[1]:.4f}",
            flush=True,
        )

        del elsa, template, x, base_out, elsa_out
        gc.collect()
        torch.cuda.empty_cache()

    print("FULL_VIT_VRAM_DONE")


if __name__ == "__main__":
    main()
