#!/usr/bin/env python3
"""Wan 2.2 S2V — generate video FROM audio (native lip-sync, no post-hoc patch).

This is a different class of model from MuseTalk/Wav2Lip. Those take finished
footage and correct the mouth afterwards. S2V samples video with the audio
embedding present from the first step, so the mouth is drawn as part of the image
because the model knows what the audio sounds like.

  python wan_s2v.py --image bobble.png --audio song.wav --seconds 5 \
      --prompt "..." --out s2v_take

Model is 16.4 GB on disk against a 16 GB card, so ComfyUI must offload blocks.
Expect slow.
"""
import argparse
import json
import os
import random
import shutil
import sys
import time
import urllib.request
import uuid

HOST = os.environ.get("P100_COMFY", "http://127.0.0.1:8188")
IN_DIR = "/home/user/ComfyUI/input"
S2V = "wan2.2_s2v_14B_fp8_scaled.safetensors"
GGUF = "Wan2.2-S2V-14B-Q4_K_M.gguf"
CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan_2.1_vae.safetensors"
AENC = "wav2vec2_large_english_fp16.safetensors"


def api(path, payload=None, timeout=120):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        f"{HOST}{path}", data=data,
        headers={"Content-Type": "application/json"} if data else {})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def build(image, audio, w, h, frames, seed, prefix, prompt, neg,
          steps, cfg, shift, audio_scale, fps, gguf=False):
    return {
        "1": ({"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": GGUF}}
              if gguf else
              {"class_type": "UNETLoader",
               "inputs": {"unet_name": S2V, "weight_dtype": "default"}}),
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": CLIP, "type": "wan", "device": "cpu"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},

        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": neg}},

        "6": {"class_type": "LoadImage", "inputs": {"image": image}},

        # audio path: file -> wav2vec2 -> embedding
        "7": {"class_type": "LoadAudio", "inputs": {"audio": audio}},
        "8": {"class_type": "AudioEncoderLoader",
              "inputs": {"audio_encoder_name": AENC}},
        "9": {"class_type": "AudioEncoderEncode",
              "inputs": {"audio_encoder": ["8", 0], "audio": ["7", 0]}},

        "10": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": shift}},

        # the node that makes this audio-DRIVEN rather than audio-adjacent
        "11": {"class_type": "WanSoundImageToVideo",
               "inputs": {"positive": ["4", 0], "negative": ["5", 0], "vae": ["3", 0],
                          "width": w, "height": h, "length": frames, "batch_size": 1,
                          "audio_encoder_output": ["9", 0], "ref_image": ["6", 0]}},

        "12": {"class_type": "KSampler",
               "inputs": {"model": ["10", 0], "seed": seed, "steps": steps, "cfg": cfg,
                          "sampler_name": "uni_pc", "scheduler": "simple",
                          "positive": ["11", 0], "negative": ["11", 1],
                          "latent_image": ["11", 2], "denoise": 1.0}},

        "13": {"class_type": "VAEDecode",
               "inputs": {"samples": ["12", 0], "vae": ["3", 0]}},
        "14": {"class_type": "CreateVideo", "inputs": {"images": ["13", 0], "fps": fps}},
        "15": {"class_type": "SaveVideo",
               "inputs": {"video": ["14", 0], "filename_prefix": prefix, "format": "mp4"}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="reference image in ComfyUI/input")
    ap.add_argument("--audio", required=True, help="audio file; copied into ComfyUI/input")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative", default="blurry, low quality, distorted face, extra limbs, "
                                         "warped mouth, cartoon artifacts, text, watermark")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=float, default=16.0)
    ap.add_argument("--w", type=int, default=480)
    ap.add_argument("--h", type=int, default=832)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--cfg", type=float, default=6.0)
    ap.add_argument("--shift", type=float, default=8.0)
    ap.add_argument("--audio-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--gguf", action="store_true",
                    help="use the Q4_K_M GGUF (native on Pascal; no fp8 dequant tax)")
    ap.add_argument("--out", default="s2v")
    a = ap.parse_args()

    base = os.path.basename(a.audio)
    if os.path.abspath(a.audio) != os.path.join(IN_DIR, base):
        shutil.copy2(a.audio, os.path.join(IN_DIR, base))
    if not os.path.exists(os.path.join(IN_DIR, a.image)):
        sys.exit(f"image not in {IN_DIR}: {a.image}")

    # Wan needs length = 4n+1
    frames = int(a.seconds * a.fps)
    frames = (frames // 4) * 4 + 1
    seed = a.seed if a.seed is not None else random.randint(1, 10 ** 9)

    print(f"[s2v] {a.image} {a.w}x{a.h} {frames}f @{a.fps}fps  audio={base}")
    print(f"[s2v] steps={a.steps} cfg={a.cfg} shift={a.shift} seed={seed}")
    print(f"[s2v] loader={'GGUF Q4_K_M (native Pascal)' if a.gguf else 'fp8 safetensors (dequant tax on sm_60)'}")

    wf = build(a.image, base, a.w, a.h, frames, seed, a.out, a.prompt,
               a.negative, a.steps, a.cfg, a.shift, a.audio_scale, a.fps, a.gguf)
    try:
        r = api("/prompt", {"prompt": wf, "client_id": str(uuid.uuid4())})
    except urllib.error.HTTPError as e:
        sys.exit("SUBMIT FAILED:\n" + e.read().decode()[:1500])
    pid = r.get("prompt_id")
    print(f"[s2v] queued {pid}")

    t0 = time.time()
    while time.time() - t0 < 7200:
        try:
            h = api(f"/history/{pid}")
        except Exception:
            h = {}
        if pid in h:
            outs = h[pid].get("outputs", {})
            files = []
            for node in outs.values():
                files += node.get("videos", []) + node.get("gifs", [])
            print(f"[s2v] done in {time.time() - t0:.0f}s")
            for f in files:
                print("  ->", f"/home/user/ComfyUI/output/{f.get('subfolder','')}/{f.get('filename')}")
            return
        st = h.get(pid, {}).get("status", {})
        if st.get("status_str") == "error":
            sys.exit("EXECUTION ERROR: " + json.dumps(st)[:1200])
        time.sleep(5)
    sys.exit("timeout")


if __name__ == "__main__":
    main()
