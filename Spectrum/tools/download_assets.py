"""Download RFUAV model weights and prepare demo data."""
import os
import shutil
import urllib.request

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ASSETS = {
    "classifier": {
        "url": "https://hf-mirror.com/datasets/kitofrank/RFUAV/resolve/main/weight/exp1/ResNet101.pth",
        "dest": os.path.join(PROJ, "example", "classify", "ckpt", "stage2.pth"),
    },
    "yolov5": {
        "url": "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt",
        "dest": os.path.join(PROJ, "example", "detect", "RFUAV_stage1.pt"),
    },
}


def download(url: str, dest: str):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 100000:
        print(f"skip existing: {dest} ({os.path.getsize(dest)} bytes)")
        return dest
    print(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=600) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f)
    print(f"saved {dest} ({os.path.getsize(dest)} bytes)")
    return dest


def create_demo_iq(path: str, duration_s: float = 0.2, fs: float = 100e6):
    """Create a small synthetic IQ file for waterfall demo."""
    import numpy as np

    n = int(duration_s * fs)
    t = np.arange(n, dtype=np.float32) / fs
    # simulate hopping narrowband bursts similar to drone RF patterns
    sig = np.zeros(n, dtype=np.complex64)
    for k, f0 in enumerate([2.4e6, 2.42e6, 2.38e6, 2.41e6]):
        mask = ((t * 4 + k) % 1.0) < 0.35
        sig[mask] += np.exp(2j * np.pi * f0 * t[mask]).astype(np.complex64)
    sig += (np.random.randn(n) + 1j * np.random.randn(n)).astype(np.complex64) * 0.05
    iq = np.empty(n * 2, dtype=np.float32)
    iq[0::2] = sig.real
    iq[1::2] = sig.imag
    os.makedirs(os.path.dirname(path), exist_ok=True)
    iq.tofile(path)
    print(f"created demo IQ: {path} ({os.path.getsize(path)} bytes)")
    return path


if __name__ == "__main__":
    for name, info in ASSETS.items():
        try:
            download(info["url"], info["dest"])
        except Exception as e:
            print(f"failed {name}: {e}")

    demo_path = os.path.join(PROJ, "example", "source", "demo_drone.iq")
    create_demo_iq(demo_path)
