#!/usr/bin/env python3
"""LTX-2.5 sampler with optional P100GemmAttention (cuBLAS COMPUTE_16F attention).

Pass A (text encode) is skipped: this uses precomputed conditioning on disk.

  bench_ltx3.py <w> <h> <frames> <steps> <cfg> <stock|gemm> <cond_base> [vae]
"""
import json, sys, time, urllib.request, threading, subprocess, os

PORT = int(os.environ.get("COMFY_PORT", 8188))
UNET = "ltx-2.5-22b-distilled-transformer-bf16-Q4_K_M.gguf"
DEFAULT_VAE = "ltx-2.5-video-vae-conv-fp32.safetensors"


def post(graph):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/prompt",
                                 data=json.dumps({"prompt": graph}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=90).read())["prompt_id"]
    except Exception as e:
        body = getattr(e, "read", lambda: b"")()
        print("SUBMIT FAILED:", e, body[:700])
        sys.exit(1)


def run(pid, tag, limit=3000):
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
            stop.set(); print(f"{tag}: TIMEOUT"); return
    stop.set(); th.join(timeout=3)

    el = time.time() - t0
    st = hist.get("status", {})
    err = ""
    for m in (st.get("messages") or []):
        if isinstance(m, list) and len(m) > 1 and "error" in str(m[0]).lower():
            err = str(m[1].get("exception_message", m[1]))[:240]
    print(f"{tag}: {el:.1f}s  status={st.get('status_str','?')}  peak_vram={max(vram or [0])} MiB")
    if err: print("   ERROR:", err)


def graph(w, h, frames, steps, cfg, mode, base, vae):
    g = {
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
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(os.environ.get("SEED", 424242))}},
        "11": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["10", 0], "guider": ["9", 0], "sampler": ["8", 0],
                          "sigmas": ["7", 0], "latent_image": ["6", 0]}},
        "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["12", 0]}},
        "14": {"class_type": "CreateVideo", "inputs": {"images": ["13", 0], "fps": 24.0}},
        "15": {"class_type": "SaveVideo",
               "inputs": {"video": ["14", 0], "filename_prefix": f"b3_{mode}", "format": "mp4"}},
    }
    model_ref = ["1", 0]
    if mode == "gemm":
        g["16"] = {"class_type": "P100GemmAttention", "inputs": {"model": ["1", 0]}}
        model_ref = ["16", 0]
    g["9"] = {"class_type": "CFGGuider",
              "inputs": {"model": model_ref, "positive": ["5", 0], "negative": ["5", 1], "cfg": cfg}}
    return g


w, h, frames, steps, cfg, mode = (int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]),
                                  int(sys.argv[4]), float(sys.argv[5]), sys.argv[6])
base = sys.argv[7] if len(sys.argv) > 7 else "train30"
vae = sys.argv[8] if len(sys.argv) > 8 else DEFAULT_VAE
tag = f"{mode} {w}x{h} {frames}f {steps}st {vae.split('-')[-1].replace('.safetensors','')}"
run(post(graph(w, h, frames, steps, cfg, mode, base, vae)), tag)
