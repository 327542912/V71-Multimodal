"""CPU-first trainable text baseline with JSON checkpoints and exact resume.

This is a compact n-gram language model for bootstrap experiments, not an LLM.
"""
from __future__ import annotations
import json, math, re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable
from v71.training.checkpoint import atomic_write_json

_TOKEN_RE = re.compile(r"[\u3400-\u9fff]|[A-Za-z]+(?:'[A-Za-z]+)?|\d+|\s+|[^\s]", re.UNICODE)

def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)

class NGramLanguageModel:
    def __init__(self, order: int = 3, min_count: int = 1):
        if order < 2:
            raise ValueError("order must be >= 2")
        self.order = order
        self.min_count = min_count
        self.counts: dict[str, Counter] = defaultdict(Counter)
        self.unigram: Counter = Counter()
        self.documents_seen = 0
        self.tokens_seen = 0

    @staticmethod
    def _key(context: tuple[str, ...]) -> str:
        return json.dumps(context, ensure_ascii=False, separators=(",", ":"))

    def train_document(self, text: str) -> int:
        tokens = tokenize(text)
        if not tokens:
            return 0
        padded = ["<BOS>"] * (self.order - 1) + tokens + ["<EOS>"]
        for i in range(self.order - 1, len(padded)):
            target = padded[i]
            self.unigram[target] += 1
            for width in range(1, self.order):
                context = tuple(padded[i-width:i])
                self.counts[self._key(context)][target] += 1
        self.documents_seen += 1
        self.tokens_seen += len(tokens)
        return len(tokens)

    def train(self, documents: Iterable[str], checkpoint_path: str | Path | None = None,
              checkpoint_every: int = 100) -> dict[str, int]:
        seen = tokens = 0
        for text in documents:
            tokens += self.train_document(text)
            seen += 1
            if checkpoint_path and seen % max(1, checkpoint_every) == 0:
                self.save(checkpoint_path)
        if checkpoint_path:
            self.save(checkpoint_path)
        return {"documents": seen, "tokens": tokens, "total_documents": self.documents_seen,
                "total_tokens": self.tokens_seen}

    def predict_next(self, context: Iterable[str], top_k: int = 5) -> list[tuple[str, float]]:
        ctx = tuple(context)[-(self.order - 1):]
        for width in range(len(ctx), 0, -1):
            counts = self.counts.get(self._key(ctx[-width:]))
            if counts:
                total = sum(counts.values())
                return [(token, count / total) for token, count in counts.most_common(top_k)]
        total = sum(self.unigram.values())
        if not total:
            return []
        return [(token, count / total) for token, count in self.unigram.most_common(top_k)]

    def generate(self, prompt: str = "", max_new_tokens: int = 80) -> str:
        output = tokenize(prompt)
        for _ in range(max_new_tokens):
            options = self.predict_next(output)
            if not options:
                break
            token = options[0][0]
            if token == "<EOS>":
                break
            output.append(token)
        return "".join(output)

    def evaluate(self, documents: Iterable[str]) -> dict[str, float | int]:
        nll = 0.0
        count = covered = 0
        vocab_size = max(1, len(self.unigram))
        total_unigrams = sum(self.unigram.values())
        for text in documents:
            tokens = tokenize(text)
            padded = ["<BOS>"] * (self.order - 1) + tokens + ["<EOS>"]
            for i in range(self.order - 1, len(padded)):
                target = padded[i]
                ctx = tuple(padded[i-(self.order-1):i])
                probs = self.predict_next(ctx, top_k=vocab_size)
                probability = next((p for t, p in probs if t == target), 1.0 / (total_unigrams + vocab_size))
                nll -= math.log(max(probability, 1e-12))
                count += 1
                covered += int(any(t == target for t, _ in probs))
        return {"tokens": count, "coverage": covered / count if count else 0.0,
                "perplexity": math.exp(min(50.0, nll / count)) if count else 0.0}

    def to_dict(self) -> dict:
        return {"schema_version": 1, "model_type": "cpu_ngram", "order": self.order,
                "min_count": self.min_count, "documents_seen": self.documents_seen,
                "tokens_seen": self.tokens_seen, "unigram": dict(self.unigram),
                "counts": {key: dict(value) for key, value in self.counts.items()}}

    def save(self, path: str | Path) -> None:
        atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "NGramLanguageModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("model_type") != "cpu_ngram":
            raise ValueError("not a V71 CPU n-gram checkpoint")
        model = cls(payload["order"], payload.get("min_count", 1))
        model.documents_seen = payload.get("documents_seen", 0)
        model.tokens_seen = payload.get("tokens_seen", 0)
        model.unigram.update(payload.get("unigram", {}))
        for key, values in payload.get("counts", {}).items():
            model.counts[key].update(values)
        return model
