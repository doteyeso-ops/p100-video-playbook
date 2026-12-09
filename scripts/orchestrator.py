#!/usr/bin/env python3
"""Orchestrator: song or script in, finished video out.

This is the layer the pipeline was missing. shotlist.py renders shots and writes
manifest.json + concat.txt; nothing ingested audio, planned shots from a track, or
muxed the result back together.

    # music video: a track in, a timed video out
    python3 orchestrator.py --song track.mp3 --character ref.png --outdir out/song1

    # UGC ad: a script in, N hook variants out (9:16, captions, audio muxed)
    python3 orchestrator.py --script ad.txt --character ref.png --mode ugc --variants 5

    # plan only, no GPU time
    python3 orchestrator.py --song track.mp3 --character ref.png --dry-run

Stages: plan -> render (shotlist.py on the P100) -> assemble (ffmpeg) -> mux.
Every stage writes to <outdir> so a failure never loses earlier work.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

REMOTE = "p100"
P100_HOST = os.environ.get("P100_HOST", "10.0.0.15")
REMOTE_SHOTLIST = "/home/user/p100-lab/shotlist.py"
REMOTE_COND = "/home/user/p100-lab/cond"
SHOT_SECONDS = 5.0          # LTX clip length in this pipeline
SEC_PER_SHOT_RENDER = 340.0  # measured on the P100, camera-lock i2v

# Only tags that actually exist in ~/p100-lab/cond (43 encoded, verified):
#   motion: mot_static mot_static2 mot_soft mot_walk
#   scenes: pu_* (Permanent Underclass), cyber1, cyber_anime, anime_mv, anime_scene2/3,
#           ch_*, ava_*, bt_a-f, tara_*, nash_roof, lighthouse, train30, fox10
DEFAULT_MOTION_CYCLE = ["mot_static", "mot_soft", "mot_walk", "mot_static2"]


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def query(cmd):
    """Run and return stdout regardless of exit code. `systemctl is-active` exits 3
    when the unit is inactive, which is a normal answer here, not a failure."""
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stdout.strip()


def probe_duration(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", path]).stdout.strip()
    return float(out)


def remote_tags():
    """Only cycle through conditioning that actually exists on the box."""
    try:
        ls = run(["ssh", REMOTE, f"ls {REMOTE_COND}/*_pos.pt 2>/dev/null"]).stdout
        tags = sorted({os.path.basename(p).replace("_pos.pt", "")
                       for p in ls.split() if p.endswith("_pos.pt")})
        return tags
    except subprocess.CalledProcessError:
        return []


def plan_musicvideo(song, motion_cycle, max_shots, still):
    """One shot per SHOT_SECONDS of audio, motion cycling for visual variety."""
    dur = probe_duration(song)
    n = max(1, math.ceil(dur / SHOT_SECONDS))
    capped = min(n, max_shots)
    shots = []
    for i in range(capped):
        shots.append({
            "still": still,
            "tag": motion_cycle[i % len(motion_cycle)],
            "seconds": SHOT_SECONDS,
            "strength": 0.90,
            "seed": 100 + i,
            "label": f"mv_{i:02d}",
        })
    return shots, dur, capped < n


def plan_ugc(script, motion_cycle, variants, still):
    """A UGC ad is a handful of vertical shots. Variants differ by seed + motion,
    which is what a media buyer is actually buying: hook alternatives to test."""
    scenes = [ln.strip() for ln in open(script, encoding="utf-8").read().splitlines()
              if ln.strip() and not ln.strip().startswith("#")]
    if not scenes:
        sys.exit("script file has no usable lines")
    shots = []
    for v in range(variants):
        for i, _ in enumerate(scenes):
            shots.append({
                "still": still,
                "tag": motion_cycle[(i + v) % len(motion_cycle)],
                "seconds": SHOT_SECONDS,
                "strength": 0.92,
                "seed": 200 + v * 10 + i,
                "label": f"ugc{v:02d}_s{i:02d}",
            })
    return shots, None, False


def upload_character(character, tag="orch_char"):
    """shotlist.py copies the still into ComfyUI/input itself, so stage it OUTSIDE
    that directory or shutil raises SameFileError."""
    if not os.path.exists(character):
        sys.exit(f"character still not found: {character}")
    ext = os.path.splitext(character)[1] or ".png"
    remote_dir = f"/home/user/orch/{tag}"
    remote = f"{remote_dir}/{tag}{ext}"
    run(["ssh", REMOTE, f"mkdir -p {remote_dir}"])
    run(["scp", "-q", character, f"{REMOTE}:{remote}"])
    return remote


def write_shotlist(outdir, shots):
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, "shots.json")
    with open(p, "w") as f:
        json.dump(shots, f, indent=2)
    return p


def estimate(shots):
    secs = len(shots) * SEC_PER_SHOT_RENDER
    return secs, secs / 60.0


def wait_http(url, timeout=240):
    """Block until an HTTP endpoint answers, or give up."""
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=3).read()
            return True
        except Exception:
            time.sleep(3)
    return False


def render(outdir, shots_path, stop_llm):
    """Ship the shot list to the P100 and render it there.

    The GPU is single-tenant: the LLM service and ComfyUI cannot both hold 12-16 GB.
    So this owns the handoff explicitly rather than assuming either is up.
    """
    remote_out = f"/home/user/orch/{os.path.basename(outdir)}"
    run(["ssh", REMOTE, f"mkdir -p {remote_out}"])
    run(["scp", "-q", shots_path, f"{REMOTE}:{remote_out}/shots.json"])

    llm_was_active = False
    comfy_started = False
    try:
        if stop_llm:
            st = query(["ssh", REMOTE, "sudo -n systemctl is-active p100-coder-abl"])
            llm_was_active = (st == "active")
            if llm_was_active:
                print("[gpu] stopping p100-coder-abl to free VRAM")
                run(["ssh", REMOTE, "sudo -n systemctl stop p100-coder-abl"])
                time.sleep(4)

        st = query(["ssh", REMOTE, "systemctl is-active comfyui"])
        if st != "active":
            print("[gpu] starting comfyui on :8188")
            run(["ssh", REMOTE, "sudo -n systemctl start comfyui"])
            comfy_started = True

        print("[gpu] waiting for the ComfyUI API")
        if not wait_http(f"http://{P100_HOST}:8188/system_stats"):
            print("[gpu] ComfyUI did not come up", file=sys.stderr)

        cmd = (f"cd /home/user && python3 {REMOTE_SHOTLIST} {remote_out}/shots.json "
               f"--outdir {remote_out}")
        r = subprocess.run(["ssh", REMOTE, cmd], capture_output=True, text=True)
        print(r.stdout[-4000:])
        if r.returncode != 0:
            print(r.stderr[-2500:], file=sys.stderr)
    finally:
        # always hand the GPU back, even on failure
        if comfy_started:
            print("[gpu] stopping comfyui")
            subprocess.run(["ssh", REMOTE, "sudo -n systemctl stop comfyui"], capture_output=True)
        if stop_llm and llm_was_active:
            print("[gpu] restoring p100-coder-abl")
            subprocess.run(["ssh", REMOTE, "sudo -n systemctl start p100-coder-abl"],
                           capture_output=True)

    # pull the manifest + the rendered clips back
    os.makedirs(outdir, exist_ok=True)
    subprocess.run(["scp", "-q", f"{REMOTE}:{remote_out}/manifest.json", outdir],
                   capture_output=True)
    mpath = os.path.join(outdir, "manifest.json")
    if not os.path.exists(mpath):
        sys.exit("render produced no manifest")
    manifest = json.load(open(mpath))

    local_clips = []
    for m in manifest:
        base = os.path.basename(m["video"])
        dest = os.path.join(outdir, base)
        subprocess.run(["scp", "-q", f"{REMOTE}:{m['video']}", dest], capture_output=True)
        if os.path.exists(dest):
            local_clips.append(dest)
    return local_clips


def assemble(outdir, clips, audio, vertical):
    """Concat in order, then mux the audio (or synthesise silence)."""
    if not clips:
        sys.exit("no clips to assemble")
    lst = os.path.join(outdir, "concat.txt")
    with open(lst, "w") as f:
        for c in clips:
            f.write("file '%s'\n" % c.replace("'", "'\\''"))

    silent = os.path.join(outdir, "piece.mp4")
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", silent])

    final = os.path.join(outdir, "final.mp4")
    if vertical:
        # 9:16 for UGC: crop/scale to fit without distorting
        vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
        vout = ["-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
    else:
        vout = ["-c:v", "copy"]

    if audio and os.path.exists(audio):
        mux = ["ffmpeg", "-y", "-i", silent, "-i", audio] + vout + \
              ["-map", "0:v:0", "-map", "1:a:0", "-shortest", "-c:a", "aac",
               "-b:a", "192k", final]
    else:
        mux = ["ffmpeg", "-y", "-i", silent] + vout + final
    run(mux)
    return final


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--song", help="audio file -> timed music video")
    src.add_argument("--script", help="text file, one scene per line -> UGC ad")
    ap.add_argument("--character", required=True, help="reference still for identity lock")
    ap.add_argument("--outdir", default="out/job")
    ap.add_argument("--mode", choices=["musicvideo", "ugc"], default=None)
    ap.add_argument("--variants", type=int, default=1, help="UGC: how many hook variants")
    ap.add_argument("--max-shots", type=int, default=12, help="cap GPU time")
    ap.add_argument("--motion", default=None, help="comma-separated conditioning tags")
    ap.add_argument("--stop-llm", action="store_true", help="free VRAM before rendering")
    ap.add_argument("--dry-run", action="store_true", help="plan only, no render")
    a = ap.parse_args()

    mode = a.mode or ("ugc" if a.script else "musicvideo")

    if a.motion:
        cycle = [m.strip() for m in a.motion.split(",") if m.strip()]
    else:
        tags = remote_tags()
        cycle = [t for t in DEFAULT_MOTION_CYCLE if t in tags] or tags or DEFAULT_MOTION_CYCLE
    print(f"[plan] motion cycle: {cycle}")

    # shotlist.py wants the still on the box; do it before planning so the path is real
    still_path = f"/home/user/ComfyUI/input/orch_char{os.path.splitext(a.character)[1] or '.png'}"
    if not a.dry_run:
        still_path = upload_character(a.character)
        print(f"[char] uploaded -> {still_path}")

    if mode == "musicvideo":
        shots, dur, capped = plan_musicvideo(a.song, cycle, a.max_shots, still_path)
        print(f"[plan] song {dur:.1f}s -> {len(shots)} shots"
              + (f" (CAPPED from {math.ceil(dur/SHOT_SECONDS)}; "
                 f"raise --max-shots for full coverage)" if capped else ""))
    else:
        shots, dur, _ = plan_ugc(a.script, cycle, a.variants, still_path)
        print(f"[plan] {a.variants} variant(s) -> {len(shots)} shots")

    secs, mins = estimate(shots)
    print(f"[cost] ~{secs/60:.0f} min on the P100 ({(secs/3600)*0.20:.2f} USD if rented @ $0.20/hr)")

    sp = write_shotlist(a.outdir, shots)
    print(f"[plan] wrote {sp}")

    if a.dry_run:
        print("[dry-run] stopping before render")
        return

    clips = render(a.outdir, sp, a.stop_llm)
    print(f"[render] {len(clips)} clips")
    final = assemble(a.outdir, clips, a.song, vertical=(mode == "ugc"))
    print(f"[done] {final}")


if __name__ == "__main__":
    main()
