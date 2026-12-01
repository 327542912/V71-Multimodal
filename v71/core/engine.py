"""Append-only stage evolution engine.

This is an interpretable reference mechanism, not a trained neural model.
"""
from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

from .state import Evidence, LiState, ObjectHistory, ShuState, Stage, XiangState


class V71Engine:
    def __init__(self) -> None:
        self.histories: dict[str, ObjectHistory] = {}

    def ingest(self, object_id: str, evidence: Evidence) -> Stage:
        if not object_id.strip():
            raise ValueError("object_id must not be empty")
        history = self.histories.setdefault(object_id, ObjectHistory(object_id))
        previous = history.current

        # Xiang changes first: preserve observations and attach the new evidence.
        prior_evidence = previous.evidence if previous else ()
        all_evidence = prior_evidence + (evidence,)
        xiang = XiangState(
            observations=tuple(item.content for item in all_evidence),
            evidence_ids=tuple(item.evidence_id for item in all_evidence),
            features={"languages": sorted({item.language for item in all_evidence})},
        )

        # Shu changes second: aggregate evidence confidence and count.
        confidence_sum = sum(item.confidence for item in all_evidence)
        shu = ShuState(
            values={
                "evidence_count": float(len(all_evidence)),
                "mean_confidence": confidence_sum / len(all_evidence),
            },
            evidence_count=len(all_evidence),
        )

        # Li changes last: produce a transparent provisional synthesis.
        distinct = tuple(dict.fromkeys(item.content for item in all_evidence))
        rationale = tuple(f"[{item.language}/{item.source}] {item.content}" for item in all_evidence)
        judgment = " | ".join(distinct)
        li = LiState(
            judgment=judgment,
            confidence=shu.values["mean_confidence"],
            rationale=rationale,
        )

        # Preserve incompatible prior judgments as a branch. This conservative
        # heuristic flags a changed judgment; semantic contradiction detection is future work.
        branch_ids: tuple[str, ...] = ()
        if previous and previous.li.judgment != li.judgment:
            branch_id = str(uuid4())
            history.branches[branch_id] = [previous]
            branch_ids = (branch_id,)

        stage = Stage(
            object_id=object_id,
            stage_index=len(history.stages),
            parent_stage_id=previous.stage_id if previous else None,
            stage_id=str(uuid4()),
            evidence=all_evidence,
            xiang=xiang,
            shu=shu,
            li=li,
            branch_ids=branch_ids,
        )
        history.stages.append(stage)
        return stage

    def get_history(self, object_id: str) -> ObjectHistory:
        return self.histories[object_id]

    def fork_current(self, object_id: str, branch_name: str) -> Stage:
        """Create a named snapshot branch from the current stage."""
        history = self.histories[object_id]
        if history.current is None:
            raise ValueError("Cannot fork an object without a stage")
        history.branches.setdefault(branch_name, []).append(history.current)
        return replace(history.current, stage_id=str(uuid4()), branch_ids=(branch_name,))
