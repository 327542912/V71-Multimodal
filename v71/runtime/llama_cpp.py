"""Run a real local GGUF language model through llama.cpp on Termux/CPU."""
from __future__ import annotations
import re, shutil, subprocess
from pathlib import Path
from v71.runtime.device import detect_device, recommended_settings

class LlamaCppError(RuntimeError):
    pass

def list_accelerators(executable: str) -> list[str]:
    """Return accelerator names reported by this exact llama.cpp build."""
    try:
        result = subprocess.run([executable, "--list-devices"], text=True,
                                capture_output=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return []
    output = (result.stdout or "") + "\n" + (result.stderr or "")
    found = []
    for line in output.splitlines():
        match = re.search(r"\b((?:Vulkan|OpenCL|CUDA|Metal|SYCL)\d+)\s*:", line, re.I)
        if match:
            found.append(match.group(1))
    return found

class LlamaCppRuntime:
    def __init__(self, model_path: str, executable: str | None = None, backend: str = "auto"):
        self.model_path = Path(model_path).expanduser()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")
        info = detect_device()
        candidate = executable or info.get("llama_cli") or "llama-cli"
        self.executable = shutil.which(candidate) if not Path(candidate).is_file() else candidate
        if not self.executable:
            raise FileNotFoundError("llama.cpp executable not found. Build/install llama-cli first; see termux/README.md")
        if backend not in {"cpu", "auto"}:
            raise ValueError("backend must be 'cpu' or 'auto'")
        self.backend = backend
        self.settings = recommended_settings(info)
        self.accelerators = list_accelerators(self.executable) if backend == "auto" else []
        self.selected_device = self.accelerators[0] if self.accelerators else None

    def _format_qwen_prompt(self, prompt: str, system: str) -> str:
        # Qwen2.5 chat template. The selected Termux setup guide uses Qwen2.5-Instruct GGUF.
        return (f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n")

    def generate(self, prompt: str, *, system: str = "You are V71, a careful multilingual assistant. Distinguish evidence from assumptions, retain conflicting evidence, and state uncertainty.",
                 max_tokens: int = 256, context: int | None = None, temperature: float = 0.7) -> str:
        full_prompt = self._format_qwen_prompt(prompt, system)
        gpu_layers = 99 if self.selected_device else 0
        args = [self.executable, "-m", str(self.model_path), "-p", full_prompt,
                "-n", str(max_tokens), "-c", str(context or self.settings["context"]),
                "-t", str(self.settings["threads"]), "-ngl", str(gpu_layers),
                "--temp", str(temperature), "--no-display-prompt"]
        if self.selected_device:
            args.extend(["--device", self.selected_device])
        completed = subprocess.run(args, text=True, capture_output=True, timeout=3600)
        if completed.returncode:
            raise LlamaCppError((completed.stderr or completed.stdout)[-4000:])
        return completed.stdout.strip()
