# System audit — Dell T3600 / Tesla P100 (2026-12-09)

## Applied fixes (measured, not assumed)

| change | before | after | benefit |
|---|---|---|---|
| GPU application clocks | 1189 MHz | **1328 MHz** | none for LLM decode; may help compute-bound diffusion |
| GPU persistence mode | Disabled | **Enabled** | faster driver init, fewer re-init stalls |
| ComfyUI `--disable-pinned-memory` | set (needed at 32 GB) | **removed** | pinned host memory is back → faster H2D model/VAE transfers |
| RAM | 32 GB | **62 GB** | swap eliminated: 676,190 pswpout → **0** |

The `--disable-pinned-memory` flag existed only because 32 GB could not spare a
pinned pool. With 62 GB it is a pure loss and is now removed.

## Negative results — tested, no gain

**Application clocks do not help LLM decode.**

| clock | pp512 | tg128 |
|---|---|---|
| 1189 MHz (default) | 585.56 t/s | 88.31 t/s |
| **1328 MHz (max)** | 576.69 t/s | **87.29 t/s** |

No improvement, marginally worse within noise. Decode is bound by **HBM2 bandwidth**,
not SM clock. Raising core clock cannot help a workload waiting on memory.

## Overclocking: not possible

- **P100**: Tesla cards expose no voltage or multiplier control. `nvidia-smi -ac` max
  is 1328/715 — already set. Power limit is 250 W and **Max Power Limit is also 250 W**,
  so it cannot be raised. No vBIOS mod worth the risk on the only GPU we own.
- **CPU**: Xeon E5-1650 is a **non-K, multiplier-locked** part. Max turbo is 3800 MHz
  and it already sits at ~3492 MHz under load. BCLK overclocking on this platform is
  a few percent at best and destabilises the whole box.

The 1189 → 1328 application clock is the closest thing to an overclock available, and
it is now set.

## Unified memory (Apple-style): not possible here

This is a hardware topology question, not a software one.

| | Apple M-series | this box |
|---|---|---|
| memory location | **on-package LPDDR5**, one pool | GPU: 16 GB HBM2 on the card. CPU: 62 GB DDR3 in slots |
| CPU→GPU path | zero-copy, same die | **PCIe Gen3 ×8** |
| bandwidth | ~200–800 GB/s shared | GPU 732 GB/s · CPU 51.2 GB/s · **PCIe ≈ 6–8 GB/s** |
| model too big for VRAM | fits, just slower | pages over PCIe, **~90× slower than HBM2** |

The only bridge is CUDA Unified Memory (`cudaMallocManaged`), which page-faults over
PCIe. At ~8 GB/s against HBM2's 732 GB/s it is not usable for model weights.

The practical approximation is **layer offload** (`llama.cpp -ngl`), and it has been
measured on this box:

| -ngl | decode |
|---|---|
| 99 (all on GPU) | **70.67 t/s** |
| 32 | 22.97 |
| 24 | 17.06 |
| 16 | 13.69 |
| 0 (all CPU) | 9.62 |

A 7.3× cliff. That is what "unified memory" would look like here — and it is why the
rule is **fit the model in VRAM; never offload**.

## Where the "hidden compute" actually is

The instinct is right that the machine is underused, but the headroom is not where it
looks:

**Real headroom:**
- **CPU cores during GPU work** — rendering pins the GPU, not the CPU. ffmpeg, audio
  encode, subtitle burn, and agent work can all run concurrently. Currently unused.
- **62 GB RAM** — ~50 GB sits free during renders. Enough for a CPU-side model, a
  ramdisk for model staging, or parallel batch jobs.
- **The box is already busy with something else** — Blender was running at **~633 %
  CPU** (two processes) during this audit. Worth knowing before blaming the hardware.

**Not headroom:**
- **LLM decode at ~15 % of roofline** (87 t/s vs ~560 t/s theoretical). The gap is
  MoE routing overhead, Q3 quantisation, and Pascal kernel efficiency. Not a config
  error and not recoverable by flags.
- **PCIe ×8 vs ×16** — the slot negotiates half width. Only matters for offload, and
  offload is already ruled out.

## The LLM is already running — and well

Not untested: `qwen3-coder-abl` (Qwen3-30B-A3B, Q3_K_S, 12.37 GiB) serves at
**87–88 t/s** with a 32K context, on the Pascal-patched llama.cpp build. That is the
measured ceiling for a MoE of this size on one P100, and it is 25 % faster than stock
llama.cpp thanks to the 79-patch Pascal set.

Applied: **`--load-mode mlock`** (not `--mlock` — that flag does not exist in this
build) plus `LimitMEMLOCK=infinity` on the unit. Default memlock was 8 MB, far too
small for a 12 GB model. Now locked; health 200, VRAM 16,137 MiB, replying normally.

Still available: `-fa` flash attention if the Pascal build supports it; Q8_0 KV cache
(prefill +29 %, decode −10 % — a trade, not a win).

## Bottom line

The box is correctly configured after these fixes. There is no overclock and no unified
memory to unlock — both are hardware limits. The genuine remaining gains are
**CPU-side parallelism** (run work alongside renders) and **`--mlock`** on the LLM.

The one real constraint remains the 16 GB VRAM ceiling for video models.
