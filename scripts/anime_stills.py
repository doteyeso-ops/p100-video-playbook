#!/usr/bin/env python3
"""Anime stills on NoobAI XL — the look LTX cannot do.

LTX-2.5 is photoreal-trained: two attempts at cel shading via prompt scored 5/10 and 2/10,
with bloom and soft gradients surviving explicit "no soft gradients" instructions. Cel look is
a model property, so decide it here, at the still stage, then animate the still.

    python3 anime_stills.py --out anime/shot01 "a neon alley at night, courier on a motorbike"
    python3 anime_stills.py --tag shot02 --w 1216 --h 832 "rooftop greenhouse, two figures"
    python3 anime_stills.py --file shots.json       # [{"out": "...", "prompt": "...", "seed": 1}]

NoobAI is a Danbooru-tag model: quality tags first, then subject, then style.
"""
import argparse, json, os, random, sys, time

sys.path.insert(0, "/home/user/p100-lab")
import p100 as H

CKPT = "noobaiXL-v1.1.safetensors"
POS_PREFIX = "masterpiece, best quality, very aesthetic, absurdres, "
NEG = ("worst quality, low quality, lowres, bad anatomy, bad hands, extra digits, "
       "watermark, signature, text, jpeg artifacts, blurry")


def graph(prompt, w, h, steps, cfg, seed, prefix, neg, sampler, sched):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode",
              "inputs": {"text": POS_PREFIX + prompt, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage",
              "inputs": {"width": w, "height": h, "batch_size": 1}},
        "5": {"class_type": "KSampler",
              "inputs": {"model": ["1", 0], "seed": seed, "steps": steps, "cfg": cfg,
                         "sampler_name": sampler, "scheduler": sched,
                         "positive": ["2", 0], "negative": ["3", 0],
                         "latent_image": ["4", 0], "denoise": 1.0}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage",
              "inputs": {"filename_prefix": prefix, "images": ["6", 0]}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts", nargs="*")
    ap.add_argument("--out", default="anime/still")
    ap.add_argument("--file")
    ap.add_argument("--w", type=int, default=832)
    ap.add_argument("--h", type=int, default=1216)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--cfg", type=float, default=6.0)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--sampler", default="dpmpp_2m")
    ap.add_argument("--sched", default="karras")
    ap.add_argument("--neg", default=NEG)
    a = ap.parse_args()

    jobs = []
    if a.file:
        jobs = [(d.get("out", f"anime/still{i:03d}"), d["prompt"], d.get("seed"))
                for i, d in enumerate(json.load(open(a.file)))]
    elif a.prompts:
        for i, p in enumerate(a.prompts):
            jobs.append((a.out if len(a.prompts) == 1 else f"{a.out}_{i:02d}", p, None))
    else:
        sys.exit("give prompts or --file")

    for i, (out, prompt, seed) in enumerate(jobs):
        seed = seed if seed is not None else (a.seed if a.seed is not None else random.randint(1, 10**9))
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        t0 = time.time()
        ok = H.submit(graph(prompt, a.w, a.h, a.steps, a.cfg, seed, out, a.neg, a.sampler, a.sched),
                      f"still:{os.path.basename(out)}")
        print(f"  {os.path.basename(out):28s} {'OK' if ok else 'FAIL'} {time.time()-t0:.0f}s seed={seed}")
        if not ok:
            sys.exit(1)

    H.free_models()
    print(f"done: {len(jobs)} stills -> ~/ComfyUI/output/")


if __name__ == "__main__":
    main()
