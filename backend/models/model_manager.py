"""Centralized model manager: device detection, model caching, status reporting."""
import os
import threading
import time
from pathlib import Path

try:
    import torch
except Exception:
    torch = None

CACHE_DIR = Path(os.environ.get("MODEL_CACHE_DIR", Path(__file__).resolve().parent / "model_cache"))

_DEVICE = None
_MODELS = {}
_LOCK = threading.Lock()
_START_TIME = time.time()


def detect_device() -> str:
    """Detect the best available compute device. Never hardcodes CUDA."""
    global _DEVICE
    if _DEVICE is not None:
        return _DEVICE
    if torch is not None and torch.cuda.is_available():
        _DEVICE = "cuda"
    else:
        _DEVICE = "cpu"
    print(f"[MODEL] Using device: {_DEVICE}")
    return _DEVICE


def device_is_cuda() -> bool:
    return detect_device() == "cuda"


def get_model(key: str):
    """Return a cached model instance, loading it lazily via the loader callback."""
    with _LOCK:
        return _MODELS.get(key)


def set_model(key: str, model) -> None:
    with _LOCK:
        _MODELS[key] = model


def load_model_once(key: str, loader) -> object:
    """Load a model once and cache it. `loader` is a zero-arg callable."""
    with _LOCK:
        if key in _MODELS:
            return _MODELS[key]
    print(f"[MODEL] Loading '{key}' ...")
    model = loader()
    with _LOCK:
        _MODELS[key] = model
    print(f"[MODEL] '{key}' loaded.")
    return model


def system_info() -> dict:
    info = {
        "device": detect_device(),
        "cuda": device_is_cuda(),
    }
    if torch is not None:
        info["torch_version"] = torch.__version__
        info["ram_gb"] = round(
            (os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")) / (1024**3), 1
        ) if hasattr(os, "sysconf") else None
        if device_is_cuda():
            try:
                info["vram_gb"] = round(
                    torch.cuda.get_device_properties(0).total_memory / (1024**3), 1
                )
            except Exception:
                info["vram_gb"] = None
    return info


def status() -> dict:
    """Human/machine-readable status of every model in the registry."""
    out = {"device": detect_device(), "uptime_s": round(time.time() - _START_TIME, 1)}
    for key, val in _MODELS.items():
        if val is None:
            continue
        out[key] = {"loaded": True, "name": getattr(val, "name", key)}
    return out
