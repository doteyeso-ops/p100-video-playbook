# LTX-2.5 on one 16 GB Tesla P100 — measured playbook

Everything here is measured on the box described below, with the raw numbers and the
negative results kept in. If a claim is an inference rather than a measurement, it says so.

## Hardware

| part | detail |
|---|---|
| GPU | 1× Tesla P100 PCIe 16 GB, sm_60, no tensor cores, no bf16, no FP8 |
| CPU | Xeon E5-1650 (6c/12t), `performance` governor, turbo on |
| RAM | 31 GB DDR3-1600 ECC + 32 GB swap (8 GB `/swap.img` + 24 GB `/mnt/p100-data/swap2.img`) |
| Disk | WD3200BPVT 5400 rpm: 86 MB/s sequential, ~4 MB/s at ~700 ms latency under mmap page faults |
| OS | Linux, driver 580, CUDA 12 |
| Network | no ethernet (`eno1: Link detected: no`), USB WiFi |

The disk matters as much as the GPU. See the cold/warm split below.

## Measurement protocol

Three rules, each learned by getting it wrong first:

1. **Warm vs cold is the whole story.** The 11.4 GB transformer is re-read from disk on
   every fresh instance. A "cold" number is mostly load time.
2. **ComfyUI caches identical graphs.** Re-submitting the same graph with the same seed
   returned in **2.0 s** — that is a cache hit, not a render. Every repeat run must vary
   the seed (`SEED=n`) or the number is meaningless.
3. **Peak VRAM from 1 Hz sampling.** `nvidia-smi --query-gpu=memory.used` polled during the
   run; the peak is what determines whether a config fits, not the steady state.

Command shape used throughout (graph in `scripts/bench_ltx3.py`):
384×256, 121 frames = 5.0 s @ 24 fps, 8 steps, `LTXVScheduler`, `CFGGuider` cfg 1.0,
`euler`, conditioning loaded from disk so the 12B text encoder never loads.

## Cold vs warm

| condition | wall clock | peak VRAM |
|---|---|---|
| cold — first run after a restart | **490.6 s** | 16,257 MiB |
| warm — same graph, model resident | **72.3 s** | 15,873 MiB |

**Model load is ~418 s — about 85% of a cold render.** Generation itself is 72 s.
If video "takes so long it's almost not worth it", that is mostly the disk, not the GPU.

## Variant comparison (all warm, 8 steps, identical conditioning, seeds varied)

| variant | run 1 | run 2 | peak VRAM |
|---|---|---|---|
| stock + `--force-fp16` (service default) | 72.3 s | 72.3 s | 15.9–16.3 GB |
| stock + fp32 VAE | 74.3 s | 74.3 s | 15.86 GB |
| `P100GemmAttention` + fp32 VAE | 72.3 s | 72.3 s | 15.88 GB |
| `ltx_fp16_hook` + `--force-fp16` | 72.3 s | 72.3 s | 15.7 GB |
| stock, no `--force-fp16` | 74.3 s | 68.2 s | 15.4–15.6 GB |
| **`ltx_fp16_hook`, no `--force-fp16`** | **60.1 s** | **55.0 s** | 15.2–15.6 GB |

Per-step cost at this config: ~9.0 s/step.

## Resolution fits — and it costs time, not VRAM

Same graph, same conditioning, 121 frames, 8 steps, warm:

| resolution | pixels vs base | wall clock | peak VRAM |
|---|---|---|---|
| 384×256 | 1.0× | **72.3 s** | 15.9 GB |
| 512×320 | 1.67× | **111.0 s** | 15.2 GB |
| 640×384 | 2.5× | **152.7 s** | 15.5 GB |
| 768×512 | **4.0×** | **240.3 s** | 15.4 GB |

Two things worth knowing:

1. **All four fit.** 768×512 — four times the pixels of the base graph — completes on a single
   16 GB card with peak VRAM *flat* at ~15.4 GB. Peak memory is dominated by the weights, not
   the attention buffers, across this whole range.
2. **Cost is sublinear in pixels.** 4× the pixels costs 3.3× the time, not 4×. 768×512 is the
   most efficient quality-per-second point measured: 240 s for a 5-second clip.

This is the practical answer to "can one P100 make real video": yes, at 768×512, at about
**240 s per 5-second shot** — roughly 48 s of GPU per second of finished video. A 3-minute
piece of 36 shots is about **2.4 hours of GPU**, versus 43 minutes at the 384×256 base.

### But those numbers assume free system RAM

The same 768×512 job measured three times, changing only the state of the page cache:

| condition | wall clock | peak VRAM |
|---|---|---|
| fresh restart, cold cache | 240.3 s | 15.4 GB |
| page cache full (25 GB encoder + models still cached), 19/31 GB RAM used | **840.7 s** | **14.3 GB** |
| same box, `echo 3 > drop_caches` first | **246.4 s** | 15.9 GB |

**3.4× slowdown, reproducibly, from RAM pressure alone.** The tell is the *lower* peak VRAM:
when RAM is tight ComfyUI's dynamic VRAM starts evicting weights to system RAM and streaming
them back per op, so the card looks emptier while the job crawls. If a render is mysteriously
slow, check `free -g` before blaming the sampler — and drop caches
(`sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`) before timing anything.

This is the same wall as everywhere else on this box: 31 GB of RAM is not enough to hold a
25 GB text encoder, a 11.4 GB transformer and a page cache at once.

## End-to-end pipeline numbers (LTX-2.5, 768x512, 121 frames, `--refine`)

These are the numbers that actually size a production job, measured through the
`p100` harness rather than a bare graph:

| stage | time | note |
|---|---|---|
| encode a new prompt (25 GB bf16 encoder, `device=default` → GPU with dynamic-VRAM paging) | **456–599 s** | load-bound; varies with disk cache |
| first render after an encode | **548 s** | includes reloading the transformer |
| **marginal shot, model resident** | **240–248 s** | the real per-shot cost |
| same job with RAM dirty (before the fix) | **1921 s** | 3.5x penalty |

So a 3-minute piece of 36 five-second shots is **~2.5 hours of rendering, ~3 hours with the
encode stage** — not the 19–25 hours you get by multiplying a dirty-cache number by 36.

### The harness bug that produced those 1921 s runs

`p100.py`'s own design note says *"encode once, save the conditioning, free all models, then
sample"* — but `cmd_video`, `cmd_i2v` and `cmd_long` all called `ensure_cond()` and went
straight to `submit()`. When the tag was missing, the 25 GB encoder stayed resident:

- **VRAM:** the transformer then OOM'd against it, even at 384x256.
- **RAM:** its page cache made the next render 3.5x slower.

Fix applied: `ensure_cond()` returns whether it encoded, and the three call sites then call
`free_models()` + `drop_caches()` — but only when an encode actually happened, so warm shots
keep their 240 s with no added sleep. Cold render measured **548 s → 340 s** after the fix.

**The general rule this encodes: a stage that loads a model must evict the previous one before
the next stage starts. On a box this size that is not an optimisation, it is correctness.**

### Encode batching: the other half of the problem

`p100 encode` frees the encoder after **every** prompt, so each prompt pays a fresh ~456–837 s
load of the 25 GB encoder. Thirty-six shots is 4–6 hours of pure disk.

`scripts/p100_batch_encode.py` submits **one graph** with a single `CLIPLoader` and N encode
chains, so the encoder loads once:

```
python3 p100_batch_encode.py scenes.json      # [{"tag": "...", "prompt": "..."}, ...]
```

Measured: **2 prompts in 488 s total** (one load), against roughly 1000 s if run serially.
The marginal cost after the load is a single forward pass, so the whole prompt set for a
music video is one load plus seconds each — not one load per shot.

Caches also need dropping **before** an encode, not only after: a dirty page cache pushed one
encode from 456 s to **837 s**. `p100.py` now does both.

### Dropping the audio branch: 14% free

Every LTX-2.5 render builds an empty audio latent, loads the audio VAE, and concatenates it into
the AV latent — which then rides through **both** sampling passes as extra attention tokens. For a
music video the generated audio is discarded anyway.

`p100 video --no-audio` removes the audio VAE, the empty audio latent and the AV concat, and
decodes the sampler output directly. Because `LTXVSeparateAVLatent` sits in the normal decode
path, the no-audio graph bypasses it too:

| | with audio | `--no-audio` |
|---|---|---|
| 768x512, `--refine`, same seed | 344 s | **296 s** |
| picture | 7/10 | 7/10 (unchanged) |
| audio track | silent | absent — correct for a music video |

Reference wiring when editing: base pass samples `5`, refine upsamples from `14`, decode reads
`14` (no refine) or `25` (refine). Pointing the decoder at the pre-sampling latent is a silent
quality bug — validate by checking every `latent_image`/`samples` reference resolves to a node
that still exists, in all four audio×refine combinations.



## The anime wall: LTX-2.5's video VAE is photographic

This is the most expensive finding in the repo, so it goes early. LTX-2.5 **cannot produce or
preserve anime**, and the cause is not prompting or sampling.

| attempt | result |
|---|---|
| 5 t2v shots, mundane scenes (door, lobby, checkpoint, clinic, debt wall), `1990s anime film still` on every prompt | **0/5 anime** — "live-action photograph", "a film set, Matrix or Fincher" |
| t2v, neon + rain + night scenes | stylised — the only hits; a neon courier read as 90s OVA |
| genuine cel-shaded still → i2v at strength 0.5 | **frame 1 already 1/10** — repainted before sampling |
| same still → i2v at strength 0.30 | **frame 1 still 1/10**; stability improved 5/10 → 9/10 |

**Strength cannot buy the drawing back.** At 0.30 the model is permitted to change only 30 % of
the frame, yet frame zero is already photographic. What strength *does* buy is structural
integrity: at 0.5 the railing warps and the skyline melts into a generic Manhattan; at 0.30 both
hold.

The mechanism is the **video VAE**. It was trained on photographs, so the latent round-trip
repaints flat colour into gradient on the way in — before any denoising happens. Denoising can
only preserve what the latent holds, and the latent never held line art.

Consequences:
- For photoreal cyberpunk, LTX is excellent and fast. Use it there.
- For anime, use a model whose VAE is anime-native (AnimateDiff + SD1.5/SDXL anime checkpoint) or
  animate stills with camera moves instead of diffusion.
- Judge i2v only against a strict-cel input. A semi-painterly input will score badly and tell you
  nothing about the model.

Prompt-side notes that still apply to photoreal work: name colours explicitly (`saturated magenta
and cyan`) because LTX otherwise desaturates to grey; atmosphere words (mist, fog, bloom) push
painterly while hard light and clean silhouettes read cleaner; text and numerals garble, so never
depend on a legible sign.



## i2v: `strength` is image adherence, not denoise

Correction to an earlier reading in this document. A reference was staged md5-identical and verified arriving through
a `LoadImage → SaveImage` probe, then run through `i2v` at several strengths:

| setting | frame 0 | frame 24 | final |
|---|---|---|---|
| strength 0.30, `--refine` | identity **2/10** — a different woman in a different city | 2/10 | — |
| **strength 0.90, `--no-refine`** | **identity 9/10, scene 9/10** | **8 / 8.5** | **7 / 8** |

At 0.30 the model barely honoured the reference and invented a new subject at frame 0; at 0.90 the same reference
held through a 49-frame pass, keeping a phone, an iced coffee, a yellow supercar and legible signage. So for identity
shots: **0.85–0.95, `--no-refine`**, and describe **motion only** in the prompt — the image carries the scene.

`--refine` is counterproductive for i2v because its first stage samples at **half resolution**, discarding the
reference detail that carries a face. And when a reference appears ignored, **probe the plumbing first**: the
two-node LoadImage probe turned a "the model cannot hold identity" conclusion into a settings bug.

**The camera prompt is what empties a 5-second frame — lock it off.** Same still, same strength, same 5 s:

| motion prompt | frame 120 |
|---|---|
| `slow camera push in` | identity 7/10 but **scene 2/10** — closed to a face close-up, props and signage cropped out |
| `the camera is locked off and completely still` | **identity 8/10, scene 9/10, framing 9/10** — every element still in shot |

Movement belongs to the subject (breathing, hair, a blink); the camera stays put. A camera move costs you the frame,
so keep any move to ~2 s. Shipping recipe at 512x512: `--seconds 5 --strength 0.90 --no-refine`, **349–370 s per
shot** — about 12 shots in 70 minutes. `scripts/shotlist.py` renders an ordered list in one process so only the first
shot pays the model load, and writes a manifest plus an ffmpeg concat list.

## Prompting: LTX desaturates unless you argue with it

Two renders, same model, same settings, same seed family:

| prompt colour language | result |
|---|---|
| "cyberpunk street at night, neon kanji signs, rain" | **greyscale** — muted yellows and greys, no saturated neon |
| "+ **saturated magenta and cyan neon**, high contrast" | **vivid** — "aggressively synthetic… vaporwave palette" |

Naming the colours explicitly flips it. Do not assume "neon" implies saturation; state the hue
and the intensity.

What still does not land: **cel shading**. Even with `flat colour blocks, hard-edged shadow
boundaries, bold black line art, no soft gradients`, the character comes out flat but the
environment renders painterly with bloom. Expect to need a style LoRA for true cel look, and
score the character and the background separately.




## Findings

### 1. Two ComfyUI services were bound to the same port

`comfyui.service` and `comfyui-audio.service` were **both** configured for `--port 8188`.
One held the socket, the other looped and re-spawned, and both allocated VRAM. The symptom
that exposed it: an 8.6 GB text encoder reporting `12.90 GiB already in use` on an empty
queue, and renders that OOM'd at random.

Fix: give each instance its own port (`8189` for the audio one). Verify exactly one
`main.py` per port before trusting any timing.

### 2. `--force-fp16` silently disables the Pascal fp16 fast path

KaneQuah's `ltx_fp16_hook` patches **fp32** `F.linear` calls with ≥256 rows inside
`LTXAVModel.forward` into cuBLAS `COMPUTE_16F` GEMMs. With `--force-fp16` the weights are
already fp16, so the hook's condition never matches and it does nothing:

- hooked + `--force-fp16`: **72.3 / 72.3 s** — identical to stock, to the tenth of a second.
- hooked, no `--force-fp16`: **60.1 / 55.0 s** vs stock 74.3 / 68.2 s — no overlap.

That is roughly **1.2×** on this card. Not the 1.5–1.7× the project reports, which is
measured at higher resolutions where the linears are a larger share.

Caveat: fp16 accumulation changes rounding, so this is **near-lossless, not bit-identical**.
The same seed produces a different but clean clip. Compare runs within the same mode.

### 3. fp32 VAE is *not* faster here — negative result

The TensorParallel project states bf16 is the slowest VAE choice on Pascal, and their
1.8× single-card result bundles fp32 VAE with 16F attention and longer VAE tiles.
Isolated at 384×256/121 frames, bf16→fp32 (exact upcast, metadata preserved) measured
**74.3 s vs 72.3 s — 2.8% slower, twice, reproducibly.**

At this resolution the VAE decode is too small a share of the render for the dtype to pay
for itself. The project's number is not wrong; it just does not transfer down to 384×256.

### 4. `P100GemmAttention` alone is break-even at this size

72.3 s with the node vs 74.3 s fp32-VAE baseline: it recovers exactly the fp32-VAE penalty
and nothing more (~2.7%). It is worth having, but it is not where the speed is at low
resolution.

### 5. The text encoder is the actual wall, and it is architectural — not just VRAM

Three separate problems, in the order they were hit:

**(a) It does not fit.** `LTX-2.5-gemma4-12b-te-Q4_K_M.gguf` is 8.6 GB on disk but
**~12.9 GB resident**, and the encode step asks for **3.75 GB more** — 16.6 GB against
15.89 GB usable. It OOMs even alone on the card with the transformer never loaded.

**(b) That GGUF is architecturally wrong for this build.** Loading it via `CLIPLoaderGGUF`
fails on `vision_model.pos_embedding`: the checkpoint has `[1120, 2, 7680]`, ComfyUI's
`Gemma4_12B` expects `[1120, 2, 3840]`. It carries a vision tower this build does not model.

**(c) The 12 GB `int8_convrot` encoder works on CPU but produces the wrong conditioning.**
It encodes in 241 s on CPU (VRAM untouched), but feeding the result to the DiT fails with
`Tensors must have same number of dimensions: got 4 and 3` — it lacks the projection that
the `gemma4-12b-**with-proj**-ltx-2.5` file carries.

**Working recipe (lossless):** run the `-with-proj-` bf16 encoder on the **CPU** through core
`CLIPLoader` (`device="cpu"` — note `CLIPLoaderGGUF` exposes no device option), save the
conditioning, then sample with only the DiT on the GPU. See `docs/TEXT-ENCODER.md`.

This is why the surviving workflows on this box all used precomputed conditioning: the
encoder was never re-runnable here, and the conditioning files were the fossil record of a
single earlier encode.

## Where this sits next to prior art

[KaneQuah/ComfyUI-P100-TensorParallel](https://github.com/KaneQuah/ComfyUI-P100-TensorParallel)
solves multi-card tensor parallelism, the cuBLAS 16F path, and multi-GPU VAE decode — with a
verification harness better than most papers. Its one-card figures are for 704×1280
two-stage on two cards' memory; a true single 16 GB card cannot hold that graph.

What is not covered there and is covered here: the single-card ceiling, the text-encoder
wall above, the cold/warm split on a slow disk, and the two negative results (`--force-fp16`
defeating the hook, fp32 VAE costing time at low resolution).

## Reproduce

```bash
# 0. exactly one instance per port
systemctl list-units 'comfyui*' --state=running

# 1. optional: the fp16 linear fast path (do NOT add --force-fp16)
cd ~/ComfyUI
.venv/bin/python custom_nodes/ComfyUI-P100-TensorParallel/tools/launch_comfyui.py \
  /home/user/ComfyUI --listen 0.0.0.0 --port 8188 --preview-method none --disable-pinned-memory

# 2. encode a prompt on CPU (VRAM stays free)
CLIPLoader(type=ltxv, device=cpu, clip_name=gemma4-12b-with-proj-ltx-2.5-bf16.safetensors)
  -> CLIPTextEncode (pos, neg) -> P100SaveConditioning

# 3. sample with only the DiT resident
python3 scripts/bench_ltx3.py 384 256 121 8 1.0 stock <cond_base>
```
