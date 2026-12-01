"""Adaptive per-level/per-layer optimization policy; framework-agnostic."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Any

@dataclass
class AdaptiveConfig:
    min_lr: float = 1e-7
    max_lr: float = 3e-3
    factor_down: float = 0.5
    factor_up: float = 1.05
    patience: int = 2
    min_delta: float = 1e-4
    warmup_steps: int = 20
    max_grad_norm: float = 1.0

@dataclass
class AdaptiveState:
    best_metric: float | None = None
    bad_epochs: int = 0
    steps: int = 0
    level_multipliers: dict[str, float] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

class AdaptiveTrainingController:
    """Adjust each optimizer group independently from validation feedback.

    Groups may declare v71_level such as xiang/shu/li or embedding/encoder/projection.
    Lower validation loss is assumed better. Group-specific initial LRs are preserved.
    """
    def __init__(self, optimizer, config: AdaptiveConfig | None = None):
        self.optimizer = optimizer
        self.config = config or AdaptiveConfig()
        self.state = AdaptiveState()
        for i, group in enumerate(optimizer.param_groups):
            key = str(group.get("v71_level", f"layer_{i}"))
            self.state.level_multipliers.setdefault(key, 1.0)
            group.setdefault("initial_lr", group.get("lr", 1e-3))
            group.setdefault("v71_level", key)

    def step(self, validation_metric: float) -> dict[str, float]:
        if not math.isfinite(float(validation_metric)):
            raise ValueError("validation metric must be finite")
        self.state.steps += 1
        improved = self.state.best_metric is None or validation_metric < self.state.best_metric - self.config.min_delta
        if improved:
            self.state.best_metric = float(validation_metric)
            self.state.bad_epochs = 0
            for key in self.state.level_multipliers:
                self.state.level_multipliers[key] = min(1.0, self.state.level_multipliers[key] * self.config.factor_up)
        else:
            self.state.bad_epochs += 1
            if self.state.bad_epochs >= self.config.patience:
                for key in self.state.level_multipliers:
                    self.state.level_multipliers[key] *= self.config.factor_down
                self.state.bad_epochs = 0
        result = {}
        for i, group in enumerate(self.optimizer.param_groups):
            key = str(group["v71_level"])
            warmup = min(1.0, self.state.steps / max(1, self.config.warmup_steps))
            lr = float(group["initial_lr"]) * self.state.level_multipliers[key] * warmup
            lr = min(self.config.max_lr, max(self.config.min_lr, lr))
            group["lr"] = lr
            result[key] = lr
        self.state.history.append({"step": self.state.steps, "metric": float(validation_metric), "lrs": dict(result)})
        return result

    def state_dict(self) -> dict[str, Any]:
        return {"config": self.config.__dict__.copy(), "state": self.state.__dict__}

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        if "config" in payload:
            self.config = AdaptiveConfig(**payload["config"])
        self.state = AdaptiveState(**payload.get("state", {}))
        for group in self.optimizer.param_groups:
            key = str(group.get("v71_level", ""))
            if key in self.state.level_multipliers:
                group["lr"] = max(self.config.min_lr, min(self.config.max_lr,
                    float(group["initial_lr"]) * self.state.level_multipliers[key]))
