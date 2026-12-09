#!/usr/bin/env python3
"""B-roll episode builder: narration + footage, no lip-sync.

The format that works: she does things and goes places, a voice carries the story.
Drops the weakest link (a talking mouth at 3-4/10) and keeps the two strong ones
(LTX scenes, Kokoro narration).

Each SCRIPT LINE becomes one shot. Narration is synthesised per line, so the cut
lands on the sentence boundary instead of being guessed.

    python tara_broll.py --script s.txt --clips a.mp4 b.mp4 c.mp4 --out EP2.mp4
    python tara_broll.py --script s.txt --clips-dir ./clips --out EP2.mp4 --music bed.wav

Notes carried from the pipeline:
  * clips are often 512x512; they are centre-cropped to 9:16 and upscaled, so a
    portrait (512x896+) source is strongly preferred.
  * burn captions with an explicit fontfile on Windows; drawtext's default font
    lookup fails there.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request

KOKORO = os.environ.get("P100_KOKORO", "http://10.0.0.15:8193")
W, H = 1080, 1920
FPS = 30
WINFONT = r"C\:/Windows/Fonts/arialbd.ttf"   # colon MUST be escaped inside the filter


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def dur(path):
    return float(sh(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                     "-of", "default=nw=1:nk=1", path]).stdout.strip())


def tts(text, voice, out_wav):
    body = json.dumps({"text": text, "voice": voice}).encode()
    req = urllib.request.Request(f"{KOKORO}/say", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = r.read()
    if not data.startswith(b"RIFF"):
        sys.exit(f"kokoro did not return wav: {data[:40]!r}")
    open(out_wav, "wb").write(data)
    return out_wav


def norm_clip(src, out, seconds, pad=0.35):
    """Centre-crop to 9:16, scale up, hold for `seconds`. Loops the source if short."""
    total = seconds + pad
    sd = dur(src)
    loops = max(1, int(total / max(sd, 0.1)) + 1)
    vf = (f"scale={W}:{H}:force_original_aspect_ratio=increase,"
          f"crop={W}:{H},setsar=1,fps={FPS}")
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for _ in range(loops):
        cmd += ["-i", src]
    if loops > 1:
        cmd += ["-filter_complex",
                "".join(f"[{i}:v]" for i in range(loops)) + f"concat=n={loops}:v=1:a=0," + vf + "[v]",
                "-map", "[v]"]
    else:
        cmd += ["-vf", vf]
    cmd += ["-t", f"{total:.3f}", "-an", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "19", "-pix_fmt", "yuv420p", out]
    sh(cmd)
    return out


def esc(t):
    return t.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\u2019").replace("%", "\\%")


def wrap(text, width=26):
    """drawtext does not wrap; a line longer than the frame is simply clipped.
    Wrap on word boundaries and let the newlines in the textfile break the line."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--clips", nargs="*", default=[])
    ap.add_argument("--clips-dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--voice", default="af_bella")
    ap.add_argument("--music")
    ap.add_argument("--music-gain", type=float, default=0.10)
    ap.add_argument("--no-caption", action="store_true")
    a = ap.parse_args()

    lines = [l.strip() for l in open(a.script, encoding="utf-8").read().splitlines()
             if l.strip() and not l.strip().startswith("#")]
    if not lines:
        sys.exit("script has no usable lines")

    clips = list(a.clips)
    if a.clips_dir:
        for f in sorted(os.listdir(a.clips_dir)):
            if f.lower().endswith((".mp4", ".mov", ".webm")):
                clips.append(os.path.join(a.clips_dir, f))
    clips = [c for c in clips if os.path.exists(c)]
    if not clips:
        sys.exit("no clips")
    print(f"[plan] {len(lines)} lines / {len(clips)} clips")

    tmp = tempfile.mkdtemp()
    segs, t0 = [], 0.0
    for i, line in enumerate(lines):
        wav = os.path.join(tmp, f"l{i}.wav")
        tts(line, a.voice, wav)
        d = dur(wav)
        src = clips[i % len(clips)]
        seg = norm_clip(src, os.path.join(tmp, f"s{i}.mp4"), d)
        segs.append({"i": i, "text": line, "wav": wav, "seg": seg,
                     "start": t0, "dur": d + 0.35})
        t0 += d + 0.35
        print(f"  {i:02d} {d:5.2f}s  {os.path.basename(src)}  {line[:48]}")

    # video concat
    lst = os.path.join(tmp, "v.txt")
    open(lst, "w").write("".join(f"file '{s['seg']}'\n" for s in segs))
    vis = os.path.join(tmp, "vis.mp4")
    sh(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst,
        "-c", "copy", vis])

    # narration concat (with a small pad between lines)
    alst = os.path.join(tmp, "a.txt")
    pad = os.path.join(tmp, "pad.wav")
    sh(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-t", "0.35",
        "-i", "anullsrc=r=24000:cl=mono", "-c:a", "pcm_s16le", pad])
    with open(alst, "w") as f:
        for s in segs:
            f.write(f"file '{s['wav']}'\nfile '{pad}'\n")
    nar = os.path.join(tmp, "nar.wav")
    sh(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", alst,
        "-c:a", "pcm_s16le", nar])

    total = min(dur(vis), dur(nar))

    # captions — drawtext accepts textfile only as a RELATIVE path here, and
    # needs the fontfile colon escaped. Verified: absolute textfile paths fail
    # with EINVAL on Windows ffmpeg. So the final render runs with cwd=tmp.
    vf = None
    if not a.no_caption:
        parts = []
        for s in segs:
            st, en = s["start"], s["start"] + s["dur"]
            open(os.path.join(tmp, f"c{s['i']}.txt"), "w", encoding="utf-8").write(
                wrap(s["text"].replace("\n", " ")))
            parts.append(
                f"drawtext=fontfile='{WINFONT}':textfile='c{s['i']}.txt':fontcolor=white:"
                f"fontsize=44:line_spacing=10:box=1:boxcolor=black@0.55:boxborderw=18:"
                f"x=(w-text_w)/2:y=h-560-th:"
                f"enable='between(t,{st:.2f},{en:.2f})'")
        vf = ",".join(parts)

    out = os.path.abspath(a.out)
    if a.music and os.path.exists(a.music):
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", "vis.mp4", "-i", "nar.wav",
               "-stream_loop", "-1", "-i", os.path.abspath(a.music)]
        fc = f"[1:a]volume=1.0[n];[2:a]volume={a.music_gain}[m];[n][m]amix=inputs=2:duration=first[a]"
        cmd += ["-filter_complex", (fc + (";" + f"[0:v]{vf}[v]" if vf else "")),
                "-map", "[a]"] + (["-map", "[v]"] if vf else ["-map", "0:v"])
    else:
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", "vis.mp4", "-i", "nar.wav"]
        cmd += (["-vf", vf] if vf else [])
        cmd += ["-map", "0:v", "-map", "1:a"]
    cmd += ["-t", f"{total:.3f}", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", out]
    sh(cmd, cwd=tmp)

    print(f"\n[done] {out}  {dur(out):.1f}s  {os.path.getsize(out)/1048576:.1f} MB")
    print(sh(["ffprobe", "-v", "error", "-select_streams", "v:0",
              "-show_entries", "stream=width,height", "-of", "default=nw=1", out]).stdout.strip())
    json.dump(segs, open(os.path.splitext(out)[0] + ".beats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
