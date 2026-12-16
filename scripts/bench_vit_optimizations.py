"""Strict-FP32 ViT attention ablation, no datasets or training required."""
import argparse
import math
import os
import statistics
import torch
from elsa_twopass_clean import twopass_attention

FLAGS = ("ELSA_FUSE_SINGLE", "ELSA_ABSORB_RESCALE", "ELSA_MONOID_MERGE", "ELSA_ADAPT_CHUNK")
MODES = {
    "original": (0,0,0,0),
    "fusion": (1,0,0,0),
    "absorb": (1,1,0,0),
    "monoid": (1,1,1,0),
    "adapt": (0,0,0,1),
    "all": (1,1,1,1),
}

def configure(mode):
    for key, value in zip(FLAGS, MODES[mode]):
        os.environ[key] = str(value)

def reference(q,k,v):
    kd = k.double().transpose(-1,-2)
    vd = v.double()
    return torch.cat([
        ((x.double() @ kd) / math.sqrt(q.shape[-1])).softmax(-1) @ vd
        for x in q.split(128, dim=-2)
    ], dim=-2)

def measure(fn, prepare, repeats):
    # Q-buffer reuse intentionally mutates its input. Supply a fresh Q for
    # every invocation, while keeping the clone outside the timed interval.
    for _ in range(3):
        q_run = prepare()
        out = fn(q_run)
        torch.cuda.synchronize()
        del out, q_run

    q_run = prepare()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    out = fn(q_run)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    del out, q_run

    times = []
    for _ in range(repeats):
        q_run = prepare()
        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        out = fn(q_run)
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
        del out, q_run
    return statistics.median(times), peak / 2**20

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--heads", nargs="+", type=int, default=[3,12])
    p.add_argument("--tokens", nargs="+", type=int, default=[197,577,1025,2305,4097])
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    p.add_argument("--single-k-partition", action="store_true", help="set block_n to the sequence length rounded up to 64, enabling the existing fused one-partition path")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(), "strict FP32 / IEEE", flush=True)
    print("heads,tokens,mode,ms,peak_delta_MiB,max_abs,relative_L2,speedup", flush=True)
    for h in args.heads:
        for n in args.tokens:
            q,k,v = [torch.randn(1,h,n,64,device="cuda",dtype=torch.float32) for _ in range(3)]
            ref = reference(q,k,v)
            block_n = ((n + 63) // 64) * 64 if args.single_k_partition else None
            if block_n is not None:
                print(f"# single K partition: N={n}, block_n={block_n}", flush=True)
            fn = lambda q_in: twopass_attention(q_in,k,v,input_precision="ieee",block_n=block_n)
            prepare = lambda: q.clone()
            base = None
            for mode in args.modes:
                configure(mode)
                q_run = prepare()
                out = fn(q_run)
                torch.cuda.synchronize()
                err = out.double() - ref
                max_abs = err.abs().max().item()
                rel = (err.norm()/ref.norm().clamp_min(1e-30)).item()
                torch.testing.assert_close(out.double(),ref,atol=2e-4,rtol=2e-4)
                del out,err,q_run
                ms,peak = measure(fn,prepare,args.repeats)
                if base is None:
                    base = ms
                speed = base / ms
                print(f"{h},{n},{mode},{ms:.6f},{peak:.3f},{max_abs:.3e},{rel:.3e},{speed:.4f}",flush=True)
            del q,k,v,ref

if __name__ == "__main__":
    main()
