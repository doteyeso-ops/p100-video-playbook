#!/usr/bin/env python3
"""Encode prompt -> saved CONDITIONING using CORE CLIPLoader with device=cpu.

Core CLIPLoader exposes `device` (CLIPLoaderGGUF does not), so this runs the 12B
text encoder on CPU and leaves the entire 16 GB of VRAM free for the video DiT.

  COMFY_PORT=8190 TE_CLIP=<file> encode_cond2.py <out_base> "<pos>" "<neg>"
"""
import json, os, sys, time, urllib.request

PORT = int(os.environ.get("COMFY_PORT", 8190))
TE = os.environ.get("TE_CLIP", "gemma4_12b_int8_convrot.safetensors")
DEV = os.environ.get("TE_DEVICE", "cpu")

out_base = sys.argv[1]
pos = sys.argv[2] if len(sys.argv) > 2 else "a cinematic shot"
neg = sys.argv[3] if len(sys.argv) > 3 else "blurry, low quality, distorted, warped, static, frozen, watermark"

graph = {
    "2": {"class_type": "CLIPLoader",
          "inputs": {"clip_name": TE, "type": "ltxv", "device": DEV}},
    "3": {"class_type": "CLIPTextEncode", "inputs": {"text": pos, "clip": ["2", 0]}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["2", 0]}},
    "5": {"class_type": "P100SaveConditioning",
          "inputs": {"conditioning": ["3", 0], "filename": out_base + "_pos"}},
    "6": {"class_type": "P100SaveConditioning",
          "inputs": {"conditioning": ["4", 0], "filename": out_base + "_neg"}},
}

req = urllib.request.Request(f"http://127.0.0.1:{PORT}/prompt",
                             data=json.dumps({"prompt": graph}).encode(),
                             headers={"Content-Type": "application/json"})
try:
    pid = json.loads(urllib.request.urlopen(req, timeout=90).read())["prompt_id"]
except Exception as e:
    body = getattr(e, "read", lambda: b"")()
    print("SUBMIT FAILED:", e, body[:900]); sys.exit(1)

print(f"queued {pid} on :{PORT} te={TE} device={DEV}")
t0 = time.time()
while time.time() - t0 < 3000:
    time.sleep(3)
    try:
        h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/history/{pid}", timeout=15).read())
    except Exception:
        continue
    if pid in h:
        st = h[pid].get("status", {})
        err = ""
        for m in (st.get("messages") or []):
            if isinstance(m, list) and len(m) > 1 and "error" in str(m[0]).lower():
                err = str(m[1].get("exception_message", m[1]))[:400]
        print(f"done in {time.time()-t0:.1f}s status={st.get('status_str')}")
        if err: print("ERROR:", err)
        break
else:
    print("TIMEOUT")
