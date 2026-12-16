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

def measure(fn, repeats):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    del out
    times = []
    for _ in range(repeats):
        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        out = fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
        del out
    return statistics.median(times), peak / 2**20

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--heads", nargs="+", type=int, default=[3,12])
    p.add_argument("--tokens", nargs="+", type=int, default=[197,577,1025,2305,4097])
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(), "strict FP32 / IEEE", flush=True)
    print("heads,tokens,mode,ms,peak_delta_MiB,max_abs,relative_L2,speedup", flush=True)
    for h in args.heads:
        for n in args.tokens:
            q,k,v = [torch.randn(1,h,n,64,device="cuda",dtype=torch.float32) for _ in range(3)]
            ref = reference(q,k,v)
            fn = lambda: twopass_attention(q,k,v,input_precision="ieee")
            base = None
            for mode in args.modes:
                configure(mode)
                out = fn()
                torch.cuda.synchronize()
                err = out.double() - ref
                max_abs = err.abs().max().item()
                rel = (err.norm()/ref.norm().clamp_min(1e-30)).item()
                torch.testing.assert_close(out.double(),ref,atol=2e-4,rtol=2e-4)
                del out,err
                ms,peak = measure(fn,args.repeats)
                # Compare each mode with the first requested mode. This keeps
                # focused ablations (e.g. monoid vs all) meaningful.
                if base is None:
                    base = ms
                speed = base / ms
                print(f"{h},{n},{mode},{ms:.6f},{peak:.3f},{max_abs:.3e},{rel:.3e},{speed:.4f}",flush=True)
            del q,k,v,ref

if __name__ == "__main__":
    main()
