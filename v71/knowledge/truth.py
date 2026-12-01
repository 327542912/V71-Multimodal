"""Evidence-weighted claim review; never equates confidence with absolute truth."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal

Relation = Literal["supports", "refutes", "contextualizes"]

@dataclass(frozen=True)
class ClaimEvidence:
    evidence_id: str
    statement: str
    relation: Relation
    source: str
    source_reliability: float = 0.5
    directness: float = 0.5
    recency: float = 0.5
    verified: bool = False

    def weight(self) -> float:
        values = (self.source_reliability, self.directness, self.recency)
        if any(not 0 <= x <= 1 for x in values):
            raise ValueError("evidence quality values must be between 0 and 1")
        return (sum(values) / 3) * (1.0 if self.verified else 0.75)

@dataclass
class ClaimRecord:
    claim_id: str
    proposition: str
    evidence: list[ClaimEvidence] = field(default_factory=list)

    def add(self, evidence: ClaimEvidence) -> None:
        if not any(x.evidence_id == evidence.evidence_id for x in self.evidence):
            self.evidence.append(evidence)

    def assess(self) -> dict[str, float | str | int]:
        support = sum(x.weight() for x in self.evidence if x.relation == "supports")
        refute = sum(x.weight() for x in self.evidence if x.relation == "refutes")
        context = sum(x.weight() for x in self.evidence if x.relation == "contextualizes")
        total = support + refute
        balance = (support - refute) / total if total else 0.0
        if not total:
            status = "unverified"
        elif balance >= 0.35:
            status = "provisionally_supported"
        elif balance <= -0.35:
            status = "provisionally_refuted"
        else:
            status = "contested"
        return {"status": status, "support_weight": support, "refute_weight": refute,
                "context_weight": context, "balance": balance, "evidence_count": len(self.evidence)}
