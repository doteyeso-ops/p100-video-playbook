#!/usr/bin/env python3
"""Tara Byte post builder: stills (and optional narration) -> vertical social video.

Two modes, because they do different jobs:

  short  -- N stills -> one 12-20s vertical post with Ken Burns motion.
            ~1 minute of encode. This is the daily volume engine; i2v costs ~204s
            per 5s shot on the P100, so motion-by-camera is ~30x cheaper.

  long   -- a script -> Kokoro narration -> stills timed to the spoken audio.
            This is the format that actually scales when generated (the
            highest-spending AI ad on record is a 184s narrated piece), and it's
            the one almost no AI persona does, so it is the differentiator.

    python tara_post.py short --stills a.png b.png c.png --out short.mp4
    python tara_post.py long  --script s.txt --stills a.png b.png --out long.mp4

Audio:
  narration comes from Kokoro TTS on the P100 (port 8193, POST /say -> wav).
  a music bed is optional; ACE-Step output can be passed with --music.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request

P100 = "p100"
KOKORO = os.environ.get("P100_KOKORO", "http://10.0.0.15:8193")
W, H = 1080, 1920          # 9:16 delivery
FPS = 30

# Tara identity: these are the files that actually hold her face.
# NOTE: ref_TARA_photo_00005_.png is a ROBOT render mislabelled with her prefix —
# it must never enter a post. Guard against it explicitly.
MISLABELLED = {"ref_TARA_photo_00005_.png"}


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def probe_duration(path):
    out = sh(["ffprobe", "-v", "error", "-show_entries", "format=duration",
              "-of", "default=nw=1:nk=1", path]).stdout.strip()
    return float(out)


def kokoro_say(text, voice, out_wav):
    """Kokoro returns raw WAV bytes from POST /say."""
    body = json.dumps({"text": text, "voice": voice}).encode()
    req = urllib.request.Request(f"{KOKORO}/say", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = r.read()
    if not data.startswith(b"RIFF"):
        sys.exit(f"kokoro did not return wav (got {data[:40]!r})")
    with open(out_wav, "wb") as f:
        f.write(data)
    return out_wav


def clean_stills(stills):
    kept, dropped = [], []
    for s in stills:
        if os.path.basename(s) in MISLABELLED:
            dropped.append(s)
        elif os.path.exists(s):
            kept.append(s)
        else:
            dropped.append(s)
    if dropped:
        print(f"[guard] excluded {len(dropped)} file(s): "
              f"{[os.path.basename(d) for d in dropped]}")
    if not kept:
        sys.exit("no usable stills")
    return kept


def build(stills, out, total_dur, music=None, narration=None, fade=0.6):
    """Ken Burns each still, chain with xfade, mux audio."""
    n = len(stills)
    per = total_dur / n
    # each clip must be long enough to overlap the next by `fade`
    clip_dur = per + (fade if n > 1 else 0)

    inputs, filters = [], []
    for i, s in enumerate(stills):
        inputs += ["-loop", "1", "-t", f"{clip_dur:.3f}", "-i", s]

    for i in range(n):
        # slow push-in; zoompan works on the scaled frame
        frames = int(round(clip_dur * FPS))
        filters.append(
            f"[{i}:v]scale={W*2}:{H*2}:force_original_aspect_ratio=increase,"
            f"crop={W*2}:{H*2},"
            f"zoompan=z='min(zoom+0.0006,1.18)':d={frames}:s={W}x{H}:fps={FPS},"
            f"setsar=1[v{i}]"
        )

    # chain xfade
    if n == 1:
        last = "v0"
    else:
        prev = "v0"
        for i in range(1, n):
            offset = per * i
            lab = f"x{i}"
            filters.append(f"[{prev}][v{i}]xfade=transition=fade:duration={fade}:"
                           f"offset={offset:.3f}[{lab}]")
            prev = lab
        last = prev

    cmd = ["ffmpeg", "-y"] + inputs
    audio_idx = None
    if narration:
        cmd += ["-i", narration]
        audio_idx = n
    if music:
        cmd += ["-stream_loop", "-1", "-i", music]
        if audio_idx is None:
            audio_idx = n
    cmd += ["-filter_complex", ";".join(filters), "-map", f"[{last}]"]

    if narration and music:
        mi = n + 1
        cmd += ["-filter_complex", ";".join(filters) +
                f";[{audio_idx}:a]volume=1.0[nar];[{mi}:a]volume=0.12[mus];"
                f"[nar][mus]amix=inputs=2:duration=first:dropout_transition=2[a]",
                "-map", "[a]"]
    elif narration:
        cmd += ["-map", f"{audio_idx}:a"]

    cmd += ["-t", f"{total_dur:.3f}", "-r", str(FPS),
            "-c:v", "libx264", "-preset", "medium", "-crf", "19",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", out]
    sh(cmd)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["short", "long"])
    ap.add_argument("--stills", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--script", help="long mode: narration text file")
    ap.add_argument("--voice", default="af_bella")
    ap.add_argument("--seconds", type=float, default=15.0, help="short mode length")
    ap.add_argument("--music", help="optional music bed file")
    ap.add_argument("--fade", type=float, default=0.6)
    a = ap.parse_args()

    stills = clean_stills(a.stills)
    print(f"[in] {len(stills)} still(s)")

    if a.mode == "short":
        total = a.seconds
        nar = None
        print(f"[plan] short: {total:.0f}s across {len(stills)} stills")
    else:
        if not a.script:
            sys.exit("long mode needs --script")
        text = open(a.script, encoding="utf-8").read().strip()
        if not text:
            sys.exit("script is empty")
        words = len(re.findall(r"\w+", text))
        tmp = tempfile.mkdtemp()
        nar = os.path.join(tmp, "narration.wav")
        print(f"[tts] {words} words via kokoro voice={a.voice}")
        kokoro_say(text, a.voice, nar)
        total = probe_duration(nar) + 0.8
        print(f"[tts] narration {total:.1f}s")

    out = build(stills, a.out, total, music=a.music, narration=nar, fade=a.fade)
    d = probe_duration(out)
    size = os.path.getsize(out) / 1048576
    print(f"[done] {out}  {d:.1f}s  {size:.1f} MB")
    sh(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,codec_name", "-of", "default=nw=1", out])
    print(sh(["ffprobe", "-v", "error", "-select_streams", "v:0",
              "-show_entries", "stream=width,height", "-of", "default=nw=1", out]).stdout)


if __name__ == "__main__":
    main()
