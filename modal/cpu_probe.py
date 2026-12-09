import modal
app = modal.App("cpu-probe")
img = modal.Image.debian_slim().pip_install("fastapi")

@app.function(image=img, timeout=120)
def hello():
    return {"ok": True, "msg": "cpu functions work"}

@app.local_entrypoint()
def main():
    try:
        print("CPU ->", hello.remote())
    except Exception as e:
        print("CPU -> FAILED:", str(e)[:200])
