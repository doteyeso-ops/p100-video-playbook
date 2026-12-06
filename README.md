# p100-video-playbook

Running modern video diffusion on a **single 16 GB Tesla P100** (sm_60) — what fits, what each
tuning lever actually buys, and the two traps nobody warns you about.

This is measurement, not opinion. Every number was produced on the box below; the negative
results are kept in deliberately, because they are the useful part.

## The box

1× Tesla P100 16 GB (no tensor cores, no bf16, no FP8) · Xeon E5-1650 · 31 GB DDR3 ECC ·
WD 5400 rpm disk · no ethernet.

## Headline numbers

LTX-2.5 distilled 22B Q4_K_M, 384×256, 121 frames (5.0 s @ 24 fps), 8 steps, warm:

| | |
|---|---|
| cold render (includes model load) | **490.6 s** |
| warm render (model resident) | **72.3 s** |
| model load, derived | **~418 s** |
| peak VRAM | 15.9 GB of 16.4 GB |
| with the fp16-linear hook, no `--force-fp16` | **55.0–60.1 s** |

**85% of a cold render is loading 11.4 GB off a slow disk.** Generation is 72 seconds.

## What this repo adds

- The **single-card** ceiling — the tensor-parallel work that exists covers multi-GPU.
- The **text-encoder wall**: the 12B encoder, not the 22B transformer, is the thing that
  does not fit. See [docs/TEXT-ENCODER.md](docs/TEXT-ENCODER.md).
- Two negative results that cost real time to find:
  - `--force-fp16` silently disables the cuBLAS-16F linear fast path (72.3 s, exactly stock).
  - Upcasting the VAE to fp32 is **2.8% slower** at 384×256, contrary to expectations.
- The measurement traps: ComfyUI graph caching (a repeated identical graph returns in 2.0 s,
  which is a cache hit, not a render) and cold-vs-warm discipline.

## The fastest path to a finished shot (measured end to end)

| stage | cost |
|---|---|
| encode **every** prompt in the piece | **~10 min total** (one 25 GB load, all prompts batched) |
| first render after encode, 768×512 `--refine` `--no-audio` | **296 s** |
| each further shot with the model warm | ~200 s |
| 36-shot, 3-minute piece | **~3 h** — not 25 h |

Four rules produced that: batch the encoder (one load, not one per prompt); drop page caches
*before* any load as well as after; free the previous stage's model before the next one starts;
and pass `--no-audio` for music work.

## Read this first

| document | what it covers |
|---|---|
| [docs/FINDINGS.md](docs/FINDINGS.md) | every measurement, the four config faults, what failed |
| [docs/TEXT-ENCODER.md](docs/TEXT-ENCODER.md) | how to encode a prompt at all on 16 GB |

## Prior art

[KaneQuah/ComfyUI-P100-TensorParallel](https://github.com/KaneQuah/ComfyUI-P100-TensorParallel)
is the strongest work in this space: multi-card tensor parallelism, cuBLAS `COMPUTE_16F`
linears and attention, bit-identical multi-GPU VAE decode, and a verification harness better
than most papers. Its one-card figures assume two cards' memory via DisTorch; a true single
16 GB card cannot hold a 704×1280 two-stage graph.

This repo is the single-card companion: what is possible with exactly one P100, one disk,
and 31 GB of RAM — and where the real limits are.

## License

MIT.
