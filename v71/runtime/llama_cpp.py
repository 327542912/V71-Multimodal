"""Run a real local GGUF language model through llama.cpp on Termux/CPU."""
from __future__ import annotations
import os, shutil, subprocess
from pathlib import Path
from v71.runtime.device import detect_device, recommended_settings

class LlamaCppError(RuntimeError):
    pass

class LlamaCppRuntime:
    def __init__(self, model_path: str, executable: str | None = None):
        self.model_path = Path(model_path).expanduser()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")
        info = detect_device()
        candidate = executable or info.get("llama_cli") or "llama-cli"
        self.executable = shutil.which(candidate) if not Path(candidate).is_file() else candidate
        if not self.executable:
            raise FileNotFoundError("llama.cpp executable not found. Build/install llama-cli first; see termux/README.md")
        self.settings = recommended_settings(info)

    def _format_qwen_prompt(self, prompt: str, system: str) -> str:
        # Qwen2.5 chat template. The selected Termux setup guide uses Qwen2.5-Instruct GGUF.
        return (f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n")

    def generate(self, prompt: str, *, system: str = "You are V71, a careful multilingual assistant. Distinguish evidence from assumptions, retain conflicting evidence, and state uncertainty.",
                 max_tokens: int = 256, context: int | None = None, temperature: float = 0.7) -> str:
        full_prompt = self._format_qwen_prompt(prompt, system)
        args = [self.executable, "-m", str(self.model_path), "-p", full_prompt,
                "-n", str(max_tokens), "-c", str(context or self.settings["context"]),
                "-t", str(self.settings["threads"]), "-ngl", "0",
                "--temp", str(temperature), "--no-display-prompt"]
        env = os.environ.copy()
        env.setdefault("GGML_VULKAN", "0")
        completed = subprocess.run(args, text=True, capture_output=True, env=env, timeout=3600)
        if completed.returncode:
            raise LlamaCppError((completed.stderr or completed.stdout)[-4000:])
        return completed.stdout.strip()
