"""Mastery tracking, spaced review, and prerequisite-aware prelearning."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

@dataclass
class LearningItem:
    item_id: str
    topic: str
    prerequisites: tuple[str, ...] = ()
    mastery: float = 0.0
    interval_days: float = 0.0
    ease: float = 2.3
    repetitions: int = 0
    due_at: str = ""
    last_score: float | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def record_result(self, score: float, now: datetime | None = None) -> None:
        if not 0 <= score <= 1:
            raise ValueError("score must be between 0 and 1")
        now = now or datetime.now(timezone.utc)
        self.last_score = score
        self.mastery = min(1.0, max(0.0, self.mastery * 0.65 + score * 0.35))
        if score < 0.6:
            self.repetitions = 0
            self.interval_days = 0.25
            self.ease = max(1.3, self.ease - 0.2)
        else:
            self.repetitions += 1
            self.ease = min(3.0, self.ease + (0.1 if score > 0.85 else 0.0))
            self.interval_days = 1.0 if self.repetitions == 1 else (
                3.0 if self.repetitions == 2 else self.interval_days * self.ease)
        self.due_at = (now + timedelta(days=self.interval_days)).isoformat()
        self.history.append({"at": now.isoformat(), "score": score, "mastery": self.mastery,
                             "next_interval_days": self.interval_days})

class LearningPlanner:
    def __init__(self, items: list[LearningItem] | None = None):
        self.items = {x.item_id: x for x in (items or [])}

    def add(self, item: LearningItem) -> None:
        self.items[item.item_id] = item

    def due_reviews(self, now: datetime | None = None) -> list[LearningItem]:
        now = now or datetime.now(timezone.utc)
        due = []
        for item in self.items.values():
            if item.due_at:
                when = datetime.fromisoformat(item.due_at)
                if when <= now:
                    due.append(item)
        return sorted(due, key=lambda x: (x.mastery, x.due_at))

    def prelearning(self, mastered_threshold: float = 0.7) -> list[LearningItem]:
        ready = []
        for item in self.items.values():
            if item.mastery >= 0.95:
                continue
            if all(self.items.get(pid) and self.items[pid].mastery >= mastered_threshold
                   for pid in item.prerequisites):
                ready.append(item)
        return sorted(ready, key=lambda x: (len(x.prerequisites), x.mastery))

    def next_session(self, review_limit: int = 5, preview_limit: int = 2) -> dict[str, list[str]]:
        reviews = self.due_reviews()[:review_limit]
        review_ids = {x.item_id for x in reviews}
        previews = [x for x in self.prelearning() if x.item_id not in review_ids][:preview_limit]
        return {"review": [x.item_id for x in reviews], "preview": [x.item_id for x in previews]}
