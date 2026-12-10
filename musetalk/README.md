# MuseTalk 1.5 on the P100 — working setup

MIT licensed (code and weights), commercially usable. Face region 256×256, runs
at ~14 it/s on the P100 — a 3.6 s clip syncs in about 7 seconds.

This is the lip-sync path that works. Wav2Lip is a silent no-op on stylised
characters: its S3FD detector finds no human face on a caricature, so it writes
the video back out unchanged and still exits 0. MuseTalk finds the face and
actually rewrites the mouth.

## Measured (cartoon, 3.6 s, 512×512)

| method | mouth vs forehead pixel change | verdict |
|---|---|---|
| Wav2Lip | 3.46 vs 3.23 (1.07×) | **no-op, silent failure** |
| MuseTalk 1.5 | 4.23 vs 2.60 (1.63×) | works, 9/10 visual |

The ratio is the test: a lip-sync pass should change the mouth far more than the
forehead. Anything near 1.0 means it did nothing.

## Install

```bash
git clone --depth 1 https://github.com/TMElyralab/MuseTalk
python3 -m venv venv && . venv/bin/activate

# >=75 is required: older setuptools pkg_resources calls pkgutil.ImpImporter,
# which Python 3.12 removed. This bites mmcv, triton and anything importing it.
pip install -U "setuptools>=75" wheel

pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install diffusers==0.30.2 transformers==4.39.2 opencv-python-headless==4.9.0.80 \
            soundfile librosa==0.11.0 einops omegaconf tqdm gdown \
            imageio imageio-ffmpeg decord face-alignment
```

Do **not** install `mmpose`/`mmcv`. See patched preprocessing below.

## Weights

```python
from huggingface_hub import snapshot_download
snapshot_download("TMElyralab/MuseTalk", local_dir="models",
                  allow_patterns=["musetalkV15/*", "musetalk/*"])
snapshot_download("stabilityai/sd-vae-ft-mse", local_dir="models/sd-vae",
                  allow_patterns=["config.json", "diffusion_pytorch_model.bin"])
snapshot_download("openai/whisper-tiny", local_dir="models/whisper",
                  allow_patterns=["config.json", "pytorch_model.bin",
                                  "preprocessor_config.json"])
```

Face-parse weights are not in the HF repo:

```bash
gdown "https://drive.google.com/uc?id=154JgKpzCPW82qINcVieuPH3fZ2e0P812" \
      -O models/face-parse-bisent/79999_iter.pth
curl -sL https://download.pytorch.org/models/resnet18-5c106cde.pth \
     -o models/face-parse-bisent/resnet18-5c106cde.pth
```

`gdown --id` was removed; use the URL form.

## The one patch: drop mmpose

Upstream `musetalk/utils/preprocessing.py` uses mmpose/RTMPose to refine a crop
box that S3FD already produced. mmpose needs mmcv, whose build fails on Python
3.12. The upstream code already falls back to the raw S3FD box whenever the
landmark box is invalid, so the S3FD box is a supported path — it just yields a
slightly looser crop, which gets resized to 256×256 anyway.

Replace `musetalk/utils/preprocessing.py` with `musetalk/preprocessing_s3fd.py`
from this repo. Public API is identical: `read_imgs`, `get_landmark_and_bbox`,
`get_bbox_range`, `resize_landmark`, `coord_placeholder`.

## Run

```bash
export PYTHONPATH=/home/user/MuseTalk     # scripts/inference.py imports musetalk.*
python scripts/inference.py \
  --inference_config configs/inference/bobble.yaml \
  --result_dir ./results/out \
  --unet_config ./models/musetalkV15/musetalk.json \
  --unet_model_path ./models/musetalkV15/unet.pth \
  --whisper_dir ./models/whisper \
  --ffmpeg_path /usr/bin \
  --fps 24 --batch_size 8 --use_float16
```

Config file:

```yaml
task_0:
 video_path: "/abs/path/in.mp4"
 audio_path: "/abs/path/speech.wav"
```

Gotchas:

- `--ffmpeg_path` is **prepended to PATH**, so point it at a directory
  (`/usr/bin`), not the binary.
- `--unet_config` defaults to the v1.0 json; set it to `musetalkV15/musetalk.json`
  or you load v1.5 weights into the v1.0 architecture.
- `--fps` must match the source clip or the audio drifts against the picture.
- Stop `comfyui` first — both want the whole 16 GB.

## What this does and doesn't fix

It rewrites the mouth to follow the supplied audio. It does **not** make the
body performance match — that comes from the video model. So the chain is:

```
LTX (audio-conditioned) -> performance and head motion
MuseTalk                -> the mouth actually follows the words
```

Verified on a caricature. Works on real faces too, but there Wav2Lip also works,
so MuseTalk costs nothing to use everywhere.

## Measured ceiling on this hardware (2026-12-09)

Every ready audio-driven video model in the ComfyUI/Wan ecosystem is **14B**:

| model | params | measured / expected |
|---|---|---|
| Wan 2.2 S2V (fp8) | 14B | **1725 s for 3 s** (measured) |
| Wan 2.2 S2V (Q4_K_M GGUF) | 14B | ~same pace — quant was not the bottleneck |
| FantasyTalking / InfiniteTalk / SkyReelsV3 TalkingAvatar | 14B | same class |

The Q4 GGUF used ~1.4 GB less VRAM and ran at the same speed as fp8. That
disproves the fp8-dequant theory: the limit is P100 **compute** on a 14B model,
not the weight format and not VRAM.

Small models are dubbing tools, and they fail on stylised characters:

| model | size | verdict on the cartoon |
|---|---|---|
| Wav2Lip | small | silent no-op (S3FD finds no face) |
| MuseTalk 1.5 | 256px | works, but 256px paste-back is soft on a 512px cartoon |
| SadTalker | 2023 | 2–4/10 |

EchoShot is 1.3B but **not audio-driven** (no audio nodes, no wav2vec refs) — it does
not solve this. LivePortrait is video-driven; audio-driven is an unshipped research
extension and the community fork is gone.

**Conclusion:** the P100 can run LTX-class generation (4 s in ~200 s, 8/10
articulation) but cannot run any audio-driven 14B model at usable speed. Word-accurate
lip-sync on a 16 GB Pascal card is not reachable. Options are a 24 GB card, or formats
where sync does not carry the shot.
