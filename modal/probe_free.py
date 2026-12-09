"""Probe: which Modal GPUs work on the free tier (no payment method)?"""
import modal

app = modal.App("p100-probe-free")

image = modal.Image.from_registry(
    "pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime", add_python="3.11"
)


@app.function(gpu="T4", image=image, timeout=600)
def probe(_):
    import torch

    p = torch.cuda.get_device_properties(0)
    return {
        "name": p.name,
        "vram_gb": round(p.total_memory / 1e9, 1),
        "sm": f"{p.major}.{p.minor}",
        "torch": torch.__version__,
    }


# one function per GPU type so we can catch the payment error per-GPU
def _mk(gpu_type):
    @app.function(gpu=gpu_type, image=image, timeout=600)
    def f(_):
        import torch

        p = torch.cuda.get_device_properties(0)
        return {
            "name": p.name,
            "vram_gb": round(p.total_memory / 1e9, 1),
            "sm": f"{p.major}.{p.minor}",
        }

    return f


@app.local_entrypoint()
def main():
    for g in ["T4", "L4", "A10G", "L40S"]:
        try:
            r = _mk(g).remote(None)
            print(f"{g:6s} -> OK  {r['name']}  {r['vram_gb']}GB  sm_{r['sm']}")
        except Exception as e:
            msg = str(e).replace("\n", " ")[:150]
            print(f"{g:6s} -> {msg}")
