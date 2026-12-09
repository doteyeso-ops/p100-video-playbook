"""Probe: confirm Modal GPU access and report the real card we get."""
import modal

app = modal.App("p100-probe")

# prebuilt torch image so we don't pay for a 2 GB install every cold start
image = modal.Image.from_registry(
    "pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime", add_python="3.11"
)


@app.function(gpu="A100", image=image, timeout=600)
def probe(gpu_name: str):
    import torch

    p = torch.cuda.get_device_properties(0)
    return {
        "requested": gpu_name,
        "name": p.name,
        "vram_gb": round(p.total_memory / 1e9, 1),
        "sm": f"{p.major}.{p.minor}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


@app.local_entrypoint()
def main():
    for g in ["A100", "L40S", "A10G"]:
        try:
            print(g, "->", probe.remote(g))
        except Exception as e:
            print(g, "-> FAILED:", str(e)[:200])
