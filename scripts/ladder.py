#!/usr/bin/env python3
"""Resolution/frame ladder: find where LTX-2.5 stops fitting on one 16 GB card.

Runs a series of warm samples and records success, time and peak VRAM for each.
OOM is a valid, useful result here - it marks the ceiling.

  COMFY_PORT=8188 ladder.py "<cond_base>" [vae]
"""
import json, os, sys, time, urllib.request, threading, subprocess

PORT = int(os.environ.get("COMFY_PORT", 8188))
UNET = "ltx-2.5-22b-distilled-transformer-bf16-Q4_K_M.gguf"
base = sys.argv[1] if len(sys.argv) > 1 else "train30"
vae = sys.argv[2] if len(sys.argv) > 2 else "ltx-2.5-video-vae-conv-bf16.safetensors"

# (w, h, frames, steps, label)
CASES = [
    (384, 256, 121, 8, "base 5.0s"),
    (512, 320, 121, 8, "1.67x px"),
    (640, 384, 121, 8, "2.5x px"),
    (704, 448, 121, 8, "3.2x px"),
    (768, 512, 121, 8, "4.0x px"),
    (704, 1280, 121, 8, "kanequah-ish"),
]


def post(graph):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/prompt",
                                 data=json.dumps({"prompt": graph}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=90).read())["prompt_id"]
    except Exception as e:
        body = getattr(e, "read", lambda: b"")()
        return ("ERR", f"{e} {body[:200]}")


def run(pid, tag, limit=2400):
    vram, stop = [], threading.Event()

    def watch():
        while not stop.is_set():
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5).stdout.strip()
                if o: vram.append(int(o))
            except Exception: pass
            time.sleep(1)

    t0 = time.time()
    th = threading.Thread(target=watch, daemon=True); th.start()
    hist = {}
    while True:
        time.sleep(2)
        try:
            h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/history/{pid}", timeout=15).read())
        except Exception:
            continue
        if pid in h:
            hist = h[pid]; break
        if time.time() - t0 > limit:
            stop.set(); return ("TIMEOUT", time.time() - t0, max(vram or [0]), "")
    stop.set(); th.join(timeout=3)
    st = hist.get("status", {})
    err = ""
    for m in (st.get("messages") or []):
        if isinstance(m, list) and len(m) > 1 and "error" in str(m[0]).lower():
            err = str(m[1].get("exception_message", m[1]))[:160]
    return (st.get("status_str", "?"), time.time() - t0, max(vram or [0]), err)


def graph(w, h, frames, steps, seed):
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": UNET}},
        "2": {"class_type": "P100LoadConditioning", "inputs": {"filename": base + "_pos"}},
        "3": {"class_type": "P100LoadConditioning", "inputs": {"filename": base + "_neg"}},
        "5": {"class_type": "LTXVConditioning",
              "inputs": {"positive": ["2", 0], "negative": ["3", 0], "frame_rate": 24.0}},
        "6": {"class_type": "EmptyLTXVLatentVideo",
              "inputs": {"width": w, "height": h, "length": frames, "batch_size": 1}},
        "7": {"class_type": "LTXVScheduler",
              "inputs": {"steps": steps, "max_shift": 2.05, "base_shift": 0.95,
                         "stretch": True, "terminal": 0.1}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "9": {"class_type": "CFGGuider",
              "inputs": {"model": ["1", 0], "positive": ["5", 0], "negative": ["5", 1], "cfg": 1.0}},
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "11": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["10", 0], "guider": ["9", 0], "sampler": ["8", 0],
                          "sigmas": ["7", 0], "latent_image": ["6", 0]}},
        "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["12", 0]}},
        "14": {"class_type": "CreateVideo", "inputs": {"images": ["13", 0], "fps": 24.0}},
        "15": {"class_type": "SaveVideo",
               "inputs": {"video": ["14", 0], "filename_prefix": f"lad_{w}x{h}", "format": "mp4"}},
    }


print(f"{'resolution':>12} {'label':>14} {'status':>9} {'time':>9} {'peakVRAM':>9}")
rows = []
for i, (w, h, f, st, label) in enumerate(CASES):
    r = post(graph(w, h, f, st, 900 + i))
    if isinstance(r, tuple):
        print(f"{w}x{h:>6} {label:>14} {'SUBMIT-ERR':>9} {'-':>9} {'-':>9}  {r[1]}")
        rows.append((w, h, label, "SUBMIT-ERR", 0, 0))
        continue
    status, el, peak, err = run(r, f"{w}x{h}")
    print(f"{w}x{h:>6} {label:>14} {status:>9} {el:>8.1f}s {peak:>8} M  {err}")
    rows.append((w, h, label, status, el, peak))
    if status != "success":
        # one OOM is informative, two in a row means stop climbing
        pass

print("\n--- summary ---")
for w, h, label, status, el, peak in rows:
    print(f"{w}x{h} ({label}): {status} {el:.0f}s peak={peak}")
