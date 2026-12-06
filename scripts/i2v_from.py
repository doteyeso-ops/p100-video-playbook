#!/usr/bin/env python3
"""Animate a single supplied still: i2v at the still's own aspect, no audio, frames captured for review.

Built for "the look is decided by the image" workflow: drop in a cel-shaded anime frame and this
preserves its aspect ratio, samples at 768 on the long edge, and renders 5 s.

    python3 i2v_from.py still.png "subtle motion, hair moves in the wind, rain falls"
    python3 i2v_from.py still.png "..." --seconds 5 --strength 0.6 --seed 1234 --tag mytag

Prints the output path and the EXTRACTED FRAME PATHS so quality can be checked against the source.
"""
import argparse, json, os, shutil, subprocess, sys, time

sys.path.insert(0, "/home/user/p100-lab")
import p100 as H

INPUT_DIR = "/home/user/ComfyUI/input"
OUTPUT_DIR = "/home/user/ComfyUI/output"
COND_DIR = "/home/user/p100-lab/cond"


def dims(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=p=0", path]).decode().strip()
    w, h = out.split(",")[:2]
    return int(w), int(h)


def fit(w, h, long_edge=768):
    """Scale to the still's aspect, 32-divisible, long edge = long_edge (cap keeps VRAM/time sane)."""
    s = long_edge / max(w, h)
    nw, nh = int(round(w * s)), int(round(h * s))
    nw, nh = max(64, nw // 32 * 32), max(64, nh // 32 * 32)
    return nw, nh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("prompt")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--long-edge", type=int, default=768)
    ap.add_argument("--w", type=int, help="explicit render width (overrides --long-edge)")
    ap.add_argument("--h", type=int, help="explicit render height")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--no-refine", action="store_true")
    a = ap.parse_args()

    if not os.path.exists(a.image):
        sys.exit(f"no such image: {a.image}")
    tag = a.tag or ("i2v_" + os.path.splitext(os.path.basename(a.image))[0])[:40]

    w0, h0 = dims(a.image)
    if a.w and a.h:
        w, h = a.w, a.h
    else:
        w, h = fit(w0, h0, a.long_edge)
    frames = int(round(a.seconds * a.fps)) + 1

    base = os.path.basename(a.image)
    shutil.copy2(a.image, os.path.join(INPUT_DIR, base))
    print(f"source {w0}x{h0} -> render {w}x{h} {frames}f {a.seconds}s  tag={tag}  strength={a.strength}")

    # conditioning for the motion prompt (one encoder load if this tag is new)
    H.drop_caches()
    t0 = time.time()
    if not os.path.exists(os.path.join(COND_DIR, tag + "_pos.pt")):
        print("encoding motion prompt (new tag)...")
        H.encode_prompt(a.prompt, tag)
    else:
        print("using cached conditioning")
    t_enc = time.time() - t0

    g = H.graph_i2v(tag, base, w, h, frames, a.seed, "i2v_from_" + tag,
                    a.fps, not a.no_refine, a.strength, False)  # audio=False
    t1 = time.time()
    ok = H.submit(g, f"i2v:{tag}")
    t_ren = time.time() - t1

    if not ok:
        H.free_models(); sys.exit("render FAILED")
    H.free_models(); H.drop_caches()

    time.sleep(2)
    vids = sorted((os.path.join(OUTPUT_DIR, f) for f in os.listdir(OUTPUT_DIR)
                   if f.startswith("i2v_from_" + tag)), key=os.path.getmtime)
    if not vids:
        sys.exit("render reported ok but no output file found")
    vid = vids[-1]

    # capture first / middle / last frames for side-by-side review against the source
    pngs = []
    for label, n in (("first", 0), ("mid", frames // 2), ("last", frames - 1)):
        p = f"/tmp/{tag}_{label}.png"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", vid,
                        "-vf", f"select=eq(n\\,{n})", "-vframes", "1", p], check=False)
        if os.path.exists(p):
            pngs.append(p)

    print(f"\nVIDEO {vid}")
    print(f"encode {t_enc:.0f}s  render {t_ren:.0f}s")
    for p in pngs:
        print(f"FRAME {p}")


if __name__ == "__main__":
    main()
