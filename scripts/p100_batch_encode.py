#!/usr/bin/env python3
"""Batch-encode N prompts in ONE 25 GB encoder load.

`p100 encode` frees the encoder after every prompt, so 36 shots cost 36 loads --
456-599 s each, i.e. 4-6 hours of nothing but disk. This submits a single graph with
one CLIPLoader and N encode chains, so the encoder loads once and every prompt is one
forward pass.

    python3 p100_batch_encode.py scenes.json          # [{"tag": "...", "prompt": "..."}, ...]
    python3 p100_batch_encode.py scenes.json --rate 24
    python3 p100_batch_encode.py tag1 "prompt one" tag2 "prompt two"

Skips tags that already have conditioning unless --force.
"""
import json, os, sys, time

sys.path.insert(0, "/home/user/p100-lab")
import p100 as H  # reuses MODELS, NEG_VIDEO, submit(), free_models(), drop_caches()

COND_DIR = "/home/user/p100-lab/cond"


def have(tag):
    return os.path.exists(os.path.join(COND_DIR, tag + "_pos.pt"))


def build(specs, rate):
    wf = {"1": {"class_type": "CLIPLoader",
                "inputs": {"clip_name": H.MODELS["encoder_bf16"], "type": "ltxv",
                           "device": "default"}}}
    nid = 10
    for tag, prompt in specs:
        p, ng, c, sp, sn = (str(nid + i) for i in range(5))
        wf[p] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 0]}}
        wf[ng] = {"class_type": "CLIPTextEncode", "inputs": {"text": H.NEG_VIDEO, "clip": ["1", 0]}}
        wf[c] = {"class_type": "LTXVConditioning",
                 "inputs": {"positive": [p, 0], "negative": [ng, 0], "frame_rate": rate}}
        wf[sp] = {"class_type": "P100SaveConditioning",
                  "inputs": {"conditioning": [c, 0], "filename": tag + "_pos"}}
        wf[sn] = {"class_type": "P100SaveConditioning",
                  "inputs": {"conditioning": [c, 1], "filename": tag + "_neg"}}
        nid += 10
    return wf


def main():
    args = sys.argv[1:]
    rate, force, rest = 24.0, False, []
    i = 0
    while i < len(args):
        if args[i] == "--force":
            force = True; i += 1
        elif args[i] == "--rate":
            rate = float(args[i + 1]); i += 2
        else:
            rest.append(args[i]); i += 1

    if not rest:
        sys.exit("usage: p100_batch_encode.py scenes.json | tag prompt [tag prompt ...]")

    if len(rest) == 1 and rest[0].endswith(".json"):
        specs = [(d["tag"], d["prompt"]) for d in json.load(open(rest[0]))]
    else:
        if len(rest) % 2:
            sys.exit("pairs required: tag prompt tag prompt ...")
        specs = list(zip(rest[0::2], rest[1::2]))

    todo = [(t, p) for t, p in specs if force or not have(t)]
    print(f"{len(specs)} prompt(s), {len(specs) - len(todo)} already cached, {len(todo)} to encode")
    if not todo:
        return
    for t, p in todo:
        print(f"  {t:22s} {p[:64]}")

    t0 = time.time()
    ok = H.submit(build(todo, rate), f"batch-encode:{len(todo)}")
    el = time.time() - t0
    H.free_models()
    H.drop_caches()

    missing = [t for t, _ in todo if not have(t)]
    if missing:
        print(f"FAILED for: {missing}")
        sys.exit(1)
    print(f"OK {len(todo)} prompts in {el:.0f}s ({el/len(todo):.1f}s each, one encoder load)")


if __name__ == "__main__":
    main()
