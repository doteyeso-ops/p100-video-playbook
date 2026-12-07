#!/usr/bin/env python3
"""Isolate whether LoadImage returns what we think it does.

Runs a two-node graph (LoadImage -> SaveImage) plus prints the size, so a mismatch between the
file on disk and the tensor ComfyUI hands to the graph is visible without any sampler involved.
"""
import json, sys, time, urllib.request

COMFY = "http://127.0.0.1:8188"


def post(path, payload):
    req = urllib.request.Request(COMFY + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=30))


def get(path):
    return json.load(urllib.request.urlopen(COMFY + path, timeout=30))


target = sys.argv[1] if len(sys.argv) > 1 else "character_ref.jpg"

graph = {
    "1": {"class_type": "LoadImage", "inputs": {"image": target}},
    "2": {"class_type": "SaveImage", "inputs": {"filename_prefix": "probe_loadimage",
                                                "images": ["1", 0]}},
}
pid = post("/prompt", {"prompt": graph, "client_id": "probe"})["prompt_id"]
t0 = time.time()
while time.time() - t0 < 120:
    h = get("/history/" + pid)
    if pid in h:
        outs = h[pid]["outputs"]
        print("STATUS", h[pid]["status"].get("status_str"))
        print("OUTPUTS", json.dumps(outs)[:400])
        break
    time.sleep(1)
else:
    print("timeout")
