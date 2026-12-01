"""Command-line entry point for V71 on Termux and Linux."""
from __future__ import annotations
import argparse
from itertools import islice
from pathlib import Path
from v71.data.mixed import iter_mixed_text
from v71.data.local import write_dataset_manifest
from v71.training.ngram import NGramLanguageModel

def build_parser():
    parser = argparse.ArgumentParser(prog="v71", description="V71 local-first cognition system")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train-text", help="train/resume the small CPU n-gram data-pipeline baseline")
    train.add_argument("--data", action="append", default=[])
    train.add_argument("--hf-dataset", action="append", default=[])
    train.add_argument("--license", action="append", default=[])
    train.add_argument("--config", action="append", default=[])
    train.add_argument("--split", default="train")
    train.add_argument("--output", default="v71_runs/text_model.json")
    train.add_argument("--manifest", default="v71_runs/dataset_manifest.json")
    train.add_argument("--order", type=int, default=3)
    train.add_argument("--max-documents", type=int, default=100000)
    train.add_argument("--checkpoint-every", type=int, default=100)
    train.add_argument("--resume", action="store_true")
    gen = sub.add_parser("generate-baseline", help="generate from the experimental n-gram baseline")
    gen.add_argument("--model", default="v71_runs/text_model.json")
    gen.add_argument("--prompt", default="")
    gen.add_argument("--tokens", type=int, default=80)
    device = sub.add_parser("device", help="detect Android/Termux CPU and runtime capabilities")
    chat = sub.add_parser("chat", help="chat with a real local GGUF LLM via llama.cpp")
    chat.add_argument("--model", required=True, help="path to a GGUF instruction model")
    chat.add_argument("--llama-cli", default=None)
    chat.add_argument("--prompt", required=True)
    chat.add_argument("--tokens", type=int, default=256)
    chat.add_argument("--context", type=int, default=None)
    chat.add_argument("--temperature", type=float, default=0.7)
    chat.add_argument("--backend", choices=("cpu", "auto"), default="auto", help="auto uses a device only if this llama.cpp binary reports one; otherwise CPU")
    return parser

def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "device":
        from v71.runtime.device import detect_device, recommended_settings
        info = detect_device()
        print({"device": info, "recommended": recommended_settings(info)})
        return 0
    if args.command == "chat":
        from v71.runtime.llama_cpp import LlamaCppRuntime
        runtime = LlamaCppRuntime(args.model, executable=args.llama_cli, backend=args.backend)
        print(runtime.generate(args.prompt, max_tokens=args.tokens,
                               context=args.context, temperature=args.temperature))
        return 0
    if args.command == "generate-baseline":
        model = NGramLanguageModel.load(args.model)
        print(model.generate(args.prompt, args.tokens))
        return 0
    if not args.data and not args.hf_dataset:
        raise SystemExit("Provide at least one --data path or --hf-dataset id")
    if len(args.license) not in (0, len(args.hf_dataset)):
        raise SystemExit("Provide one expected --license for each --hf-dataset")
    if len(args.config) not in (0, len(args.hf_dataset)):
        raise SystemExit("Provide one --config for each --hf-dataset")
    hf_specs = []
    for i, dataset_id in enumerate(args.hf_dataset):
        spec = {"dataset_id": dataset_id, "split": args.split}
        if args.license: spec["license_id"] = args.license[i]
        if args.config and args.config[i]: spec["config"] = args.config[i]
        hf_specs.append(spec)
    output = Path(args.output)
    model = NGramLanguageModel.load(output) if args.resume and output.exists() else NGramLanguageModel(args.order)
    if args.data:
        write_dataset_manifest(args.data, args.manifest)
    documents = iter_mixed_text(args.data, hf_specs)
    stats = model.train(islice(documents, args.max_documents), output, args.checkpoint_every)
    print({"training": stats, "checkpoint": str(output), "manifest": args.manifest})
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
