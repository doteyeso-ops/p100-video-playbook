# Encoding a prompt on one 16 GB card

The gemma4-12b text encoder is the hardest part of running LTX-2.5 on a single 16 GB
Pascal card — harder than the 22B transformer. This is the procedure that works.

## Why it is hard

| file | size on disk | resident | fits with 16 GB? |
|---|---|---|---|
| `gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` | 25 GB | ~25 GB | no (VRAM) / yes (RAM + swap) |
| `LTX-2.5-gemma4-12b-te-Q4_K_M.gguf` | 8.6 GB | ~12.9 GB | **no** — encode needs +3.75 GB |
| `gemma4_12b_int8_convrot.safetensors` | 12 GB | ~12 GB | no, and wrong output (see below) |

The encode step needs the weights **plus** ~3.75 GB of working buffers. On a 15.89 GB card
even the Q4 GGUF fails: `12.90 GiB in use`, `Tried to allocate 3.75 GiB`.

This is not a tuning problem. Lightricks' own tracker documents the encoder needing
~24–27 GB and OOMing 16 GB cards at a 29 GB peak
([ComfyUI-LTXVideo #303](https://github.com/Lightricks/ComfyUI-LTXVideo/issues/303)).
The project's requirements page asks for **32 GB+ VRAM**.

## Three traps, in the order you will hit them

### 1. The Q4 GGUF encoder is architecturally wrong for this build

`CLIPLoaderGGUF` + `LTX-2.5-gemma4-12b-te-Q4_K_M.gguf` fails on load:

```
Error(s) in loading state_dict for Gemma4_12B:
  vision_model.pos_embedding: model torch.Size([1120, 2, 3840]),
                              checkpoint torch.Size([1120, 2, 7680])
```

The file carries a vision tower this ComfyUI build does not model. Existence on disk is
not evidence that a file works — this one had never successfully encoded anything, which
is why every older workflow on the box used precomputed conditioning.

### 2. `CLIPLoaderGGUF` has no `device` option

Only core `CLIPLoader` exposes `device` (`default` | `cpu`). If you want the encoder off the
GPU you must use the safetensors file, not the GGUF.

### 3. The 12 GB int8 encoder runs but produces the wrong conditioning

`gemma4_12b_int8_convrot.safetensors` on CPU encodes successfully in **241 s** with VRAM
untouched — then the DiT rejects it:

```
Tensors must have same number of dimensions: got 4 and 3
```

It is missing the projection that the `-with-proj-` file carries. Name your files carefully:
`with-proj` is the one LTX-2.5 needs.

## The recipe

**Stage 1 — encode on CPU (VRAM stays completely free).**

```
CLIPLoader(clip_name=gemma4-12b-with-proj-ltx-2.5-bf16.safetensors,
           type=ltxv, device=cpu)
  -> CLIPTextEncode(positive)  -> P100SaveConditioning(filename="<name>_pos")
  -> CLIPTextEncode(negative)  -> P100SaveConditioning(filename="<name>_neg")
```

RAM requirement is ~25 GB, so this box needs swap: 31 GB RAM + 32 GB swap survives, but it
thrashes. Give the box real RAM (64 GB) and this becomes a comfortable one-off.

**Stage 2 — sample with only the transformer resident.**

```
P100LoadConditioning("<name>_pos"/"_neg") -> LTXVConditioning -> guider -> sampler
UnetLoaderGGUF(ltx-2.5-22b-distilled-...-Q4_K_M.gguf) -> guider
```

The encoder never loads, so the full 16 GB belongs to the DiT and its attention buffers.

## Why precompute at all

- **It is one-time.** The conditioning is prompt-specific but reusable forever. A 36-shot
  music video needs 36 encodes total, not 36 per render.
- **It removes the ceiling.** With the encoder off the card, resolution is limited by the
  DiT alone — which is what makes anything above 384×256 possible at all.
- **It is lossless.** No requantization, no smaller encoder, no quality trade. The encoder
  runs at full bf16 precision; only its *location* changes.

## Do not do this

- **Do not quantize the encoder to Q2_K to fit.** llama.cpp's own table puts Q2_K at
  +56% perplexity on an 8B model ("extreme quality loss — not recommended"), and the
  `int8` variant above is proof that a smaller encoder can silently produce conditioning
  the DiT cannot even consume.
- **Do not use `--lowvram` alone on a current ComfyUI.** Dynamic VRAM is on by default and
  makes `--lowvram` a no-op; the documented combination that actually moves text encoders
  to CPU is `--disable-dynamic-vram --lowvram`.

## How long an encode actually takes, and why

The bf16 encoder loaded fully on CPU (`loaded completely; 24999.98 MB loaded`,
`dtype: torch.float16`) and then **did not finish a single short prompt in 30 minutes** — killed.

The reason is documented by the people who built a working quant: the LTX text path
**pads short prompts to 1024 tokens**. A one-token CPU forward through all 48 layers plus both
projections takes **35.94 s** on their hardware; 1024 padded tokens is the same order of
magnitude multiplied out, which is exactly what we observed.

So CPU encoding is not a viable interactive path on this CPU. It is viable as a *batch*
operation, and it is free of VRAM. The real fixes are a GPU-resident quant (below) or waiting
for the 64 GB RAM upgrade so at least the model stops thrashing swap.

## The encoder you actually want

`elix3r/gemma4-12b-with-proj-ltx-2.5-GGUF` publishes the correct artifact — the same 686
tensors, **both projection heads bundled**, at:

| quant | size | note |
|---|---|---|
| Q2_K | 5.96 GB | smallest |
| Q4_K_M | **8.41 GB** | fits 16 GB with its buffers — the one to use |
| Q5_K_M | 9.51 GB | highest precision that still fits |

It needs a one-line loader patch (`gemma4` added to `TXT_ARCH_LIST` in
`ComfyUI-GGUF/loader.py`); stock ComfyUI-GGUF rejects the truthful `general.architecture=gemma4`.

**This repository is gated** and requires accepting the LTX-2.5 licence on Hugging Face before
it will download. That is an account action, not something a script can do.

## Quantizing a text encoder without destroying it

Measured by the `roman220220/LTX-2.5-GGUF` author against bf16, same runtime, 3 period prompts,
97 frames at 960×544:

| encoder | LPIPS ↓ | SSIM ↑ | PSNR |
|---|---|---|---|
| Q8_0 | **0.099** | 0.879 | 26.3 |
| Q4_K | 0.385 | 0.609 | 17.8 |

And the finding that matters more than the quant level:

> a first Q8_0 encoder [with norms quantized] lost the prompt's period style entirely
> (LPIPS 0.68 to bf16 — "archival 16mm film" came out as modern cinema); with the norms in f32
> the same Q8_0 encoder is at 0.099.

**The 1-D RMSNorm weights must stay f32.** Quantizing them silently destroys the prompt's
stylistic content while leaving the file structurally valid and the model loading fine. Any
"lossless compression" of a text encoder that does not exempt norms is not lossless — it is
style deletion that no VRAM metric will show you.

Their own conclusion matches: *keep the encoder at Q8_0 unless memory forces Q4_K.*

## Sizing reference

Approximate encoder cost is what decides the whole config. For a 12B encoder on this class
of hardware:

| setting | VRAM | note |
|---|---|---|
| bf16 on CPU | 0 | loads, but 1024-token padding makes it >30 min here |
| bf16 on GPU | 25 GB | does not fit |
| Q4_K_M with projections | ~8.4 GB | fits with buffers — needs the gated repo |
| Q4 GGUF without projections | 12.9 GB | does not fit, and wrong arch here anyway |
| int8_convrot | ~12 GB | fits alone, wrong conditioning (no proj) |

