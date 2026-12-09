#!/usr/bin/env python3
"""Generate a song with ACE-Step 1.5 through ComfyUI, for the music-video pipeline.

slop.cc starts from a song. This is where ours comes from, locally: tags + lyrics
in, a finished track with vocals out. That track then becomes the audio the video
model conditions on — which is the whole point, and what Kokoro/TTS can't do.

    python3 ace_song.py --tags "dark synthpop, female vocal, breathy" \
        --lyrics lyrics.txt --seconds 30 --bpm 96 --key "A minor" --out tara_song

Writes into ComfyUI/output/audio/ and prints the path.
"""
import argparse
import json
import os
import sys
import time
import urllib.request
import uuid

HOST = os.environ.get("P100_COMFY", "http://127.0.0.1:8188")
UNET = "acestep_v1.5_xl_sft_bf16.safetensors"
CLIP = "qwen_1.7b_ace15.safetensors"      # 1.7b is the larger text encoder
VAE = "ace_1.5_vae.safetensors"


def api(path, payload=None, timeout=60):
    url = f"{HOST}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def build(tags, lyrics, seconds, bpm, tsig, language, key, seed, steps, cfg):
    return {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": CLIP, "type": "ace", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},

        "4": {"class_type": "TextEncodeAceStepAudio1.5",
              "inputs": {"clip": ["2", 0], "tags": tags, "lyrics": lyrics,
                         "seed": seed, "bpm": bpm, "duration": float(seconds),
                         "timesignature": tsig, "language": language,
                         "keyscale": key, "generate_audio_codes": True,
                         "cfg_scale": cfg, "temperature": 0.85,
                         "top_p": 0.9, "top_k": 0, "min_p": 0.0}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},

        "6": {"class_type": "EmptyAceStep1.5LatentAudio",
              "inputs": {"seconds": float(seconds), "batch_size": 1}},

        "7": {"class_type": "KSampler",
              "inputs": {"model": ["1", 0], "seed": seed, "steps": steps, "cfg": cfg,
                         "sampler_name": "euler", "scheduler": "simple",
                         "positive": ["4", 0], "negative": ["5", 0],
                         "latent_image": ["6", 0], "denoise": 1.0}},

        "8": {"class_type": "VAEDecodeAudio",
              "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},

        "9": {"class_type": "SaveAudio",
              "inputs": {"audio": ["8", 0], "filename_prefix": "audio/ace"}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True)
    ap.add_argument("--lyrics", required=True, help="file with lyrics ([inst] for instrumental)")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--bpm", type=int, default=96)
    ap.add_argument("--tsig", default="4")
    ap.add_argument("--language", default="en")
    ap.add_argument("--key", default="A minor")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=2.0)
    a = ap.parse_args()

    lyrics = open(a.lyrics, encoding="utf-8").read().strip()
    seed = a.seed if a.seed is not None else uuid.uuid4().int % (2**31)
    wf = build(a.tags, lyrics, a.seconds, a.bpm, a.tsig, a.language, a.key,
               seed, a.steps, a.cfg)

    print(f"[ace] {a.seconds:.0f}s  bpm={a.bpm}  key={a.key}  seed={seed}")
    r = api("/prompt", {"prompt": wf, "client_id": str(uuid.uuid4())})
    pid = r.get("prompt_id")
    if not pid:
        sys.exit(f"submit failed: {r}")
    print(f"[ace] queued {pid}")

    t0 = time.time()
    while time.time() - t0 < 1800:
        h = api(f"/history/{pid}")
        if pid in h:
            outs = h[pid].get("outputs", {})
            files = []
            for node in outs.values():
                files += node.get("audio", []) + node.get("files", [])
            print(f"[ace] done in {time.time()-t0:.0f}s")
            for f in files:
                p = f"/home/user/ComfyUI/output/{f.get('subfolder','')}/{f.get('filename')}"
                print("  ->", p)
            return
        time.sleep(4)
    sys.exit("timeout waiting for ACE")


if __name__ == "__main__":
    main()
