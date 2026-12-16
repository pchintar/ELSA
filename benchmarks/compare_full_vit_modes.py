"""Controlled full-ViT comparison: native SDPA, original ELSA, optimized ELSA."""
from __future__ import annotations

import argparse
import copy
import gc
import os
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import timm
from elsa_twopass_clean import patch_timm_attention

MB = 1024**2

# Keep the same IEEE tiled kernel family in both ELSA modes. The four
# algorithmic optimizations and Q-buffer reuse are what differ.
COMMON_FLAGS = {"ELSA_IEEE_TILED_SHORT": "1"}
ORIGINAL_FLAGS = {
    "ELSA_FUSE_SINGLE": "0",
    "ELSA_ABSORB_RESCALE": "0",
    "ELSA_MONOID_MERGE": "0",
    "ELSA_ADAPT_CHUNK": "0",
    "ELSA_REUSE_Q_AS_OUT": "0",
}
OPTIMIZED_FLAGS = {
    "ELSA_FUSE_SINGLE": "1",
    "ELSA_ABSORB_RESCALE": "1",
    "ELSA_MONOID_MERGE": "1",
    "ELSA_ADAPT_CHUNK": "1",
    "ELSA_REUSE_Q_AS_OUT": "1",
}


def set_flags(flags: dict[str, str]) -> None:
    for key in (*COMMON_FLAGS, *ORIGINAL_FLAGS, *OPTIMIZED_FLAGS):
        os.environ.pop(key, None)
    os.environ.update(COMMON_FLAGS)
    os.environ.update(flags)


def set_input_size(model: torch.nn.Module, image_size: int) -> None:
    if hasattr(model, "set_input_size"):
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


@torch.inference_mode()
def measure_peak(model: torch.nn.Module, x: torch.Tensor) -> tuple[float, float, float, float]:
    model(x)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    base_reserved = torch.cuda.memory_reserved()
    y = model(x)
    torch.cuda.synchronize()
    peak_alloc = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    del y
    return (
        peak_alloc / MB,
        peak_reserved / MB,
        (peak_alloc - base_alloc) / MB,
        (peak_reserved - base_reserved) / MB,
    )


@torch.inference_mode()
def graph_median_ms(model: torch.nn.Module, x: torch.Tensor, warmup: int, iters: int) -> float:
    static_x = x.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            model(static_x)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        model(static_x)
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()

    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))

    del graph, static_x, stream
    torch.cuda.synchronize()
    return statistics.median(samples)


@torch.inference_mode()
def run_mode(template, x, mode, args):
    if mode == "native_sdpa":
        set_flags(ORIGINAL_FLAGS)
        model = copy.deepcopy(template).eval().to("cuda", dtype=torch.float32)
    else:
        set_flags(ORIGINAL_FLAGS if mode == "original_elsa" else OPTIMIZED_FLAGS)
        model = copy.deepcopy(template).eval()
        report = patch_timm_attention(model, elsa_kwargs={"input_precision": "ieee"})
        if report.vit_attention == 0:
            raise RuntimeError("No ViT attention modules were patched")
        model = model.to("cuda", dtype=torch.float32)

    mem = measure_peak(model, x)
    out = model(x).float().cpu()
    ms = graph_median_ms(model, x, args.warmup, args.iters)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return ms, mem, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--image-size", type=int, nargs="+", default=[512, 1024])
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=30)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is not visible. Run inside an allocated GPU session.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"GPU: {torch.cuda.get_device_name(0)} | FP32 IEEE | batch={args.batch}")
    print("All modes use identical weights, inputs, precision, and CUDA-graph timing.")
    print("image,tokens,mode,latency_ms,peak_alloc_MiB,peak_reserved_MiB,incremental_alloc_MiB,incremental_reserved_MiB,speedup_vs_native,speedup_vs_original,max_abs_vs_native")

    for size in args.image_size:
        torch.manual_seed(1234 + size)
        template = timm.create_model(args.model, pretrained=False).eval()
        set_input_size(template, size)
        tokens = token_count(template, size)
        head_dim = int(template.blocks[0].attn.head_dim)
        if head_dim != 64:
            raise SystemExit(f"Expected head_dim=64 for current ELSA path; got {head_dim}")
        x = torch.randn(args.batch, 3, size, size, device="cuda", dtype=torch.float32)

        results = {}
        native_out = None
        for mode in ("native_sdpa", "original_elsa", "optimized_elsa"):
            ms, mem, out = run_mode(template, x, mode, args)
            if mode == "native_sdpa":
                native_out = out
            max_abs = 0.0 if mode == "native_sdpa" else (out - native_out).abs().max().item()
            results[mode] = (ms, mem, max_abs)
            print(
                f"{size},{tokens},{mode},{ms:.6f},"
                f"{mem[0]:.3f},{mem[1]:.3f},{mem[2]:.3f},{mem[3]:.3f},"
                f"{float('nan') if mode == 'native_sdpa' else results['native_sdpa'][0] / ms:.4f},"
                f"{float('nan') if mode != 'optimized_elsa' else results['original_elsa'][0] / ms:.4f},"
                f"{max_abs:.6g}",
                flush=True,
            )
            if mode != "native_sdpa":
                torch.testing.assert_close(out, native_out, atol=2e-4, rtol=2e-4)
            del out

        native_ms = results["native_sdpa"][0]
        original_ms = results["original_elsa"][0]
        optimized_ms = results["optimized_elsa"][0]
        print(
            f"# {size}: optimized/original speedup={original_ms / optimized_ms:.4f}x; "
            f"original/native={native_ms / original_ms:.4f}x; "
            f"optimized/native={native_ms / optimized_ms:.4f}x",
            flush=True,
        )
        del template, x, native_out
        gc.collect()
        torch.cuda.empty_cache()

    print("FULL_VIT_THREE_WAY_DONE")


if __name__ == "__main__":
    main()
