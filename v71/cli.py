"""Command-line entry point for Termux-friendly CPU training."""
from __future__ import annotations
import argparse
from itertools import islice
from pathlib import Path
from v71.data.mixed import iter_mixed_text
from v71.data.local import write_dataset_manifest
from v71.training.ngram import NGramLanguageModel

def build_parser():
    parser = argparse.ArgumentParser(prog="v71", description="V71 CPU-first text learning")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train-text", help="train/resume the CPU text baseline")
    train.add_argument("--data", action="append", default=[], help="local file or directory; repeatable")
    train.add_argument("--hf-dataset", action="append", default=[], help="public Hugging Face dataset id; repeatable")
    train.add_argument("--license", action="append", default=[], help="declared dataset license, one per --hf-dataset")
    train.add_argument("--config", action="append", default=[], help="optional HF dataset config, one per --hf-dataset")
    train.add_argument("--split", default="train")
    train.add_argument("--output", default="v71_runs/text_model.json")
    train.add_argument("--manifest", default="v71_runs/dataset_manifest.json")
    train.add_argument("--order", type=int, default=3)
    train.add_argument("--max-documents", type=int, default=100000)
    train.add_argument("--checkpoint-every", type=int, default=100)
    train.add_argument("--resume", action="store_true")
    test = sub.add_parser("generate", help="generate a short continuation")
    test.add_argument("--model", default="v71_runs/text_model.json")
    test.add_argument("--prompt", default="")
    test.add_argument("--tokens", type=int, default=80)
    return parser

def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "generate":
        model = NGramLanguageModel.load(args.model)
        print(model.generate(args.prompt, args.tokens))
        return 0
    if not args.data and not args.hf_dataset:
        raise SystemExit("Provide at least one --data path or --hf-dataset id")
    if len(args.license) not in (0, len(args.hf_dataset)):
        raise SystemExit("Provide one --license for each --hf-dataset, in matching order")
    if len(args.config) not in (0, len(args.hf_dataset)):
        raise SystemExit("Provide one --config for each --hf-dataset, in matching order")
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
