#!/usr/bin/env python3
"""Render an ordered shot list back-to-back, keeping the model warm.

Every i2v run pays a model load; at 12+ shots that dominates. This renders the whole list in one
process, so only the first shot pays it. Each shot is a locked-off i2v pass from a still.

    python3 shotlist.py shots.json --outdir shots
    python3 shotlist.py shots.json --dry-run

shots.json:
    [
      {"still": "/tmp/char.png", "tag": "mot_static", "seconds": 5,
       "strength": 0.90, "seed": 101, "label": "opening"},
      ...
    ]

`tag` must be an EXISTING conditioning tag (~/p100-lab/cond/<tag>_pos.pt). Conditioning is the
scene — never point a shot at another shot's tag. Encode new motion prompts first with
p100_batch_encode.py.

Writes <outdir>/manifest.json (ordered) and <outdir>/concat.txt for ffmpeg assembly.
"""
import argparse, json, os, shutil, subprocess, sys, time

sys.path.insert(0, "/home/user/p100-lab")
import p100 as H

INPUT_DIR = "/home/user/ComfyUI/input"
OUTPUT_DIR = "/home/user/ComfyUI/output"
COND_DIR = "/home/user/p100-lab/cond"


def dims(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                   "-show_entries", "stream=width,height",
                                   "-of", "csv=p=0", path]).decode().strip()
    w, h = out.split(",")[:2]
    return int(w), int(h)


def fit(w, h, w_override=None, h_override=None):
    if w_override and h_override:
        return w_override, h_override
    s = 512.0 / min(w, h)          # 512 on the short edge, aspect preserved
    nw, nh = int(round(w * s)), int(round(h * s))
    return max(64, nw // 32 * 32), max(64, nh // 32 * 32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shotlist")
    ap.add_argument("--outdir", default="shots")
    ap.add_argument("--w", type=int)
    ap.add_argument("--h", type=int)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    shots = json.load(open(a.shotlist))
    if not shots:
        sys.exit("empty shot list")

    for i, s in enumerate(shots):
        if not os.path.exists(s["still"]):
            sys.exit(f"shot {i}: missing still {s['still']}")
        if not os.path.exists(os.path.join(COND_DIR, s["tag"] + "_pos.pt")):
            sys.exit(f"shot {i}: no conditioning for tag '{s['tag']}' - encode it first")

    os.makedirs(a.outdir, exist_ok=True)
    plan = []
    for i, s in enumerate(shots):
        w0, h0 = dims(s["still"])
        w, h = fit(w0, h0, a.w, a.h)
        frames = int(round(s.get("seconds", 5) * a.fps)) + 1
        plan.append((i, s, w, h, frames))

    if a.dry_run:
        for i, s, w, h, frames in plan:
            print(f"{i:02d} {s.get('label',''):16s} {s['tag']:14s} {w}x{h} {frames}f "
                  f"strength={s.get('strength',0.9)} seed={s.get('seed',0)}")
        return

    H.drop_caches()        # once, before the first load
    manifest, t_all = [], time.time()
    for i, s, w, h, frames in plan:
        base = os.path.basename(s["still"])
        shutil.copy2(s["still"], os.path.join(INPUT_DIR, base))
        prefix = f"shot_{i:02d}"
        g = H.graph_i2v(s["tag"], base, w, h, frames, s.get("seed", 1), prefix,
                        a.fps, False, s.get("strength", 0.90), False)  # no refine, no audio
        t0 = time.time()
        ok = H.submit(g, f"shot:{i:02d}:{s.get('label','')}")
        el = time.time() - t0
        if not ok:
            print(f"  shot {i:02d} FAILED after {el:.0f}s")
            break
        time.sleep(1)
        vids = sorted((os.path.join(OUTPUT_DIR, f) for f in os.listdir(OUTPUT_DIR)
                       if f.startswith(prefix)), key=os.path.getmtime)
        if not vids:
            print(f"  shot {i:02d}: no output found")
            break
        manifest.append({"index": i, "label": s.get("label", ""), "tag": s["tag"],
                         "video": vids[-1], "seconds": s.get("seconds", 5),
                         "strength": s.get("strength", 0.90), "seed": s.get("seed"),
                         "render_s": round(el, 1)})
        print(f"  shot {i:02d} {s.get('label',''):16s} {el:6.0f}s -> {os.path.basename(vids[-1])}")

    if not manifest:
        sys.exit("nothing rendered")

    with open(os.path.join(a.outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(a.outdir, "concat.txt"), "w") as f:
        for m in manifest:
            f.write("file '%s'\n" % m["video"].replace("'", "'\\''"))

    total = time.time() - t_all
    print(f"\n{len(manifest)}/{len(plan)} shots in {total/60:.1f} min "
          f"({total/max(1,len(manifest)):.0f}s each)")
    print("manifest:", os.path.join(a.outdir, "manifest.json"))
    print("assemble: ffmpeg -f concat -safe 0 -i %s -c copy %s/piece.mp4"
          % (os.path.join(a.outdir, "concat.txt"), a.outdir))
    H.free_models()


if __name__ == "__main__":
    main()
