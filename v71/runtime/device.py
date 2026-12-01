"""Runtime capability detection for Android/Termux and Linux."""
from __future__ import annotations
import os, platform, shutil
from pathlib import Path

def detect_device() -> dict:
    system = platform.system()
    machine = platform.machine().lower()
    is_termux = "com.termux" in os.environ.get("PREFIX", "") or "TERMUX_VERSION" in os.environ
    android = Path("/system/build.prop").exists() or "ANDROID_ROOT" in os.environ or is_termux
    mem_total_kb = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_total_kb = int(line.split()[1])
                break
    except OSError:
        pass
    cpuinfo = ""
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text().lower()
    except OSError:
        pass
    features = sorted({f for f in ("asimd", "neon", "asimddp", "dotprod", "i8mm", "sve") if f in cpuinfo})
    return {
        "os": system, "machine": machine, "android": android, "termux": is_termux,
        "cpu_count": os.cpu_count() or 1, "memory_total_mb": round(mem_total_kb / 1024) if mem_total_kb else None,
        "arm_features_detected": features,
        "llama_cli": shutil.which("llama-cli") or shutil.which("llama"),
        "vulkaninfo": shutil.which("vulkaninfo"),
        "opencl_info": shutil.which("clinfo"),
        "recommended_backend": "cpu",
        "note": "Acceleration is selected only when a compatible runtime/device is detected; CPU remains the safe fallback."
    }

def recommended_settings(info: dict | None = None) -> dict:
    info = info or detect_device()
    cores = max(1, int(info["cpu_count"]))
    ram = info.get("memory_total_mb") or 4096
    # Leave CPU headroom for Android UI and background services.
    threads = max(1, min(cores - 1 if cores > 2 else cores, 6))
    if ram >= 10000:
        model_profile, context = "3B-Q4_K_M-or-smaller", 4096
    elif ram >= 6000:
        model_profile, context = "1.5B-Q4_K_M", 3072
    else:
        model_profile, context = "1B-Q4-or-smaller", 2048
    return {"threads": threads, "context": context, "model_profile": model_profile,
            "gpu_layers": 0, "memory_reserve_mb": 2500}
