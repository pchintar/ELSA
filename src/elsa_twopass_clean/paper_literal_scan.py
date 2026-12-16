"""Literal paper scan, FP32 noncausal d=64; experimental reference."""
import torch
import triton
from pathlib import Path
from functools import lru_cache
from torch.utils.cpp_extension import load
from .attention_parallel_scan import _summary_blelloch_upsweep_kernel, _scan_last_to_out_kernel

@lru_cache(None)
def extension():
    return load(name="elsa_literal_scan", sources=[str(Path(__file__).with_name("paper_literal_scan.cu"))], extra_cuda_cflags=["-O3"], verbose=False)

@torch.inference_mode()
def literal_attention(q,k,v,chunk=128):
    assert q.shape == k.shape == v.shape and q.ndim == 4
    assert q.dtype == k.dtype == v.dtype == torch.float32 and q.is_cuda and k.device == v.device == q.device
    b,h,n,d=q.shape
    assert d == 64 and n > 0 and chunk > 0
    q,k,v=(x.contiguous() for x in (q,k,v))
    bh=b*h
    parts=triton.cdiv(n,128)
    out=torch.empty_like(q)
    dummy=torch.empty(1,device=q.device)
    ext=extension()
    # CUDA phase1 layout [partition,row,bh] matches existing reducer with BLOCK_M=1.
    for start in range(0,n,chunk):
        rows=min(chunk,n-start)
        def buffers(p):
            m=torch.empty(p*rows*bh,device=q.device,dtype=torch.float32)
            return m,torch.empty_like(m),torch.empty((p*rows*bh,64),device=q.device,dtype=torch.float32)
        a=buffers(parts)
        c=buffers(triton.cdiv(parts,2)) if parts>1 else None
        ext.phase1(q,k,v,*a,start,rows)
        p=parts
        while p>1:
            nxt=triton.cdiv(p,2)
            _summary_blelloch_upsweep_kernel[(nxt,rows,bh)](*a,*c,p,rows,bh,64,1,64,num_warps=4)
            a,c=c,a
            p=nxt
        _scan_last_to_out_kernel[(rows,bh)](*a,out,dummy,dummy,start,n,64,0,rows,bh,1,64,False,num_warps=4)
    return out
