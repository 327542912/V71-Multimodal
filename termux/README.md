# V71 on Redmi K70E / Termux (12 GB RAM, Dimensity, CPU-first)

## Honest capability target

This device can run a **real pretrained instruction LLM locally** in GGUF quantized form. The current V71 CLI invokes llama.cpp for neural language generation. The stage ledger, evidence assessment, review planner, and local dataset pipeline are present as separate framework modules; automatic RAG retrieval and full stage-ledger orchestration inside every LLM chat turn are still under development.

Do not confuse the experimental n-gram baseline with the LLM: it is only a data-pipeline test. The phone is not a realistic platform for pretraining a multi-billion-parameter model from random initialization. It can run inference and manage/learn from local knowledge; parameter fine-tuning is a separate, very slow and memory-constrained task.

## 1. Prepare Termux

Use current Termux from F-Droid or the official GitHub release. Keep model files under Termux home for better filesystem performance.

```bash
pkg update && pkg upgrade -y
pkg install git cmake clang make ninja python git-lfs -y
termux-setup-storage
termux-wake-lock

cd ~
git clone https://github.com/327542912/V71-Multimodal.git
cd ~/V71-Multimodal
python -m pip install -e .
python -m v71.cli device
```

## 2. Build llama.cpp for the phone CPU

The first target is a portable ARM64 CPU build. llama.cpp detects supported CPU kernels at runtime; CPU remains the reliable fallback.

```bash
cd ~
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF
cmake --build build --config Release -j2 --target llama-cli
mkdir -p $PREFIX/bin
ln -sf ~/llama.cpp/build/bin/llama-cli $PREFIX/bin/llama-cli
llama-cli --help
```

If compilation is killed by Android memory pressure, use `-j1`, close other apps, and keep Termux in the foreground. Start with CPU. Vulkan/OpenCL acceleration is optional and must be detected and benchmarked; do not assume the Dimensity GPU is automatically available to Termux.

## 3. Download a real pretrained LLM

Recommended first model: Qwen2.5-3B-Instruct GGUF, Q4_K_M quantization (about 2.1 GB according to the model card). It is an instruction-tuned 3.09B-parameter model with Chinese, English, Japanese, and other multilingual support. The model card declares a Qwen-specific research license; review its current terms before use, especially for commercial use. If memory pressure is high, use the 1.5B Q4_K_M variant.

```bash
python -m pip install -U huggingface_hub
mkdir -p ~/models/v71
hf download Qwen/Qwen2.5-3B-Instruct-GGUF \
  qwen2.5-3b-instruct-q4_k_m.gguf \
  --local-dir ~/models/v71
```

If that exact filename is not listed by the model repository, inspect its Files tab and choose the Q4_K_M file. Do not download the full repository.

## 4. Run it through V71

```bash
cd ~/V71-Multimodal
python -m v71.cli chat \
  --model ~/models/v71/qwen2.5-3b-instruct-q4_k_m.gguf \
  --prompt "用中文解释象动、数动、理动之间的因果关系。" \
  --tokens 256 --context 4096
```

The V71 runtime uses llama.cpp with CPU threads selected conservatively to leave resources for Android. Backend mode defaults to `auto`: it asks the installed llama.cpp binary to list its compiled devices. If a compatible Vulkan/OpenCL/CUDA device is actually reported, V71 offloads only a small initial group of layers (8) and leaves the rest on CPU; if no accelerator is reported, it uses CPU only. Use `--backend cpu` to force CPU-only execution. This does not assume that the Mali GPU or MediaTek NPU is available through Termux.

## 5. Phone-local datasets and public datasets

Phone-local text sources support TXT, MD, JSONL (text/content/body field), and CSV (text/content/body column). Use Android shared storage after `termux-setup-storage`:

```bash
python -m v71.cli train-text \
  --data ~/storage/shared/Download/V71Corpus \
  --output ~/storage/shared/V71/baseline.json \
  --manifest ~/storage/shared/V71/dataset_manifest.json \
  --checkpoint-every 50 --max-documents 5000
```

This command trains the small n-gram baseline to validate ingestion/checkpoint/resume. It does **not** fine-tune the 3B neural model. Dataset ingestion for the LLM will be used by V71's retrieval/memory layer first; neural fine-tuning requires a separate adapter-training implementation and should be benchmarked before claiming it works on this phone.

For public Hugging Face streams install `python -m pip install datasets huggingface_hub`. Only use datasets after checking source, license, privacy, revision and underlying item rights. The license allowlist is a first filter, not legal clearance. Local and public sources can be mixed through the current streaming data path.

## 6. Persistence and resume

Save model GGUF files and V71 data/checkpoints under `~/` or `~/storage/shared/V71`, not only in a transient process. Keep a second copy of the dataset manifest and checkpoints. Never commit large weights, private datasets, personal data or tokens to the public GitHub repository.

## Current limitations

- Verified target: ARM64 CPU inference via llama.cpp; acceleration is optional.
- Not yet verified on this exact Redmi K70E: native compilation, throughput, thermal throttling, Vulkan availability, and long-session stability.
- Full neural pretraining from scratch on the phone is not a viable target.
- Neural LoRA fine-tuning on the phone is not yet implemented or validated. The first useful route is pretrained LLM inference + local retrieval memory + V71 stage evolution, followed by small adapter tuning only if device tests support it.
