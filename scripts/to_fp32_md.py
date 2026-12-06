#!/usr/bin/env python3
"""Upcast a bf16 safetensors VAE to fp32, PRESERVING safetensors metadata.

Pascal (sm_60) has no bf16 hardware, so a bf16 checkpoint forces emulated bf16 compute.
Upcasting bf16->fp32 is exact. The metadata MUST be carried over: it holds the model
config (encoder_base_channels etc.), and without it ComfyUI builds the wrong architecture
(256 base channels instead of 128) and the state_dict load fails on shape mismatch.
"""
import sys, os
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

src, dst = sys.argv[1], sys.argv[2]
print(f"loading {src} ({os.path.getsize(src)/2**30:.2f} GB)")
with safe_open(src, framework="pt") as f:
    md = f.metadata()
print("metadata keys:", list(md) if md else None)

sd = load_file(src)
out, dtypes = {}, {}
for k, v in sd.items():
    d = str(v.dtype)
    dtypes[d] = dtypes.get(d, 0) + 1
    out[k] = v.to(torch.float32) if v.is_floating_point() else v

print("source dtypes:", dtypes, "| tensors:", len(out))
save_file(out, dst, metadata=md)
print(f"wrote {dst} ({os.path.getsize(dst)/2**30:.2f} GB)")

with safe_open(dst, framework="pt") as f:
    md2 = f.metadata()
    print("verify metadata present:", bool(md2),
          "| config kept:", "config" in (md2 or {}),
          "| tensors:", len(list(f.keys())))
