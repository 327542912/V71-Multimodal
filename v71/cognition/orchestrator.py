"""V71 cognition orchestration: model perception + append-only Xiang/Shu/Li evolution."""
from __future__ import annotations

import json
import os
import tempfile
import urllib.error
import urllib.request
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from v71.core.engine import V71Engine
from v71.core.state import Evidence, LiState, ObjectHistory, ShuState, Stage, XiangState


class ModelEndpointError(RuntimeError):
    """Raised when the local model cannot produce a valid structured result."""


class OpenAICompatibleClient:
    """OpenAI-compatible local inference client. Never consumes reasoning_content."""

    def __init__(self, base_url="http://127.0.0.1:8080/v1", model="local-model", timeout=600):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def extract(self, text: str, language: str = "zh", prior_context: dict | None = None) -> dict[str, Any]:
        schema = {
            "observations": ["claims directly stated or observable in the input"],
            "relations": ["relationships between observations"],
            "quantities": {"name": 0.0},
            "hypotheses": ["possible explanations, explicitly provisional"],
            "counterevidence": ["information that weakens a prior hypothesis"],
            "contradictions": [{"target": "prior evidence or hypothesis", "reason": "why it conflicts"}],
            "uncertainties": ["missing information or limits"],
            "confidence": 0.0,
        }
        system = (
            "You are the structured perception component of V71. Return ONLY one valid JSON object "
            "matching this schema: " + json.dumps(schema, ensure_ascii=False) + ". "
            "Rules: do not invent facts; copy only claims supported by the input into observations; "
            "put explanations in hypotheses; do not convert hypotheses into facts; "
            "compare the new input with prior_context and list only clear potential conflicts; "
            "a changed state is not automatically a contradiction; preserve uncertainty; "
            "confidence must reflect evidence quality, not fluency."
        )
        user = (
            "language=" + language + "\nprior_context="
            + json.dumps(prior_context or {}, ensure_ascii=False)
            + "\nnew_input=" + text
        )
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.1,
            "max_tokens": 900,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise ModelEndpointError("本地模型接口请求失败：" + str(exc)) from exc

        choices = result.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ModelEndpointError(
                "模型没有返回正式 content。请关闭 thinking 或检查 llama-server 模板；"
                "V71 不会把 reasoning_content 当作答案。"
            )
        start, end = content.find("{"), content.rfind("}")
        if start < 0 or end <= start:
            raise ModelEndpointError("模型没有返回有效 JSON。")
        try:
            parsed = json.loads(content[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ModelEndpointError("模型 JSON 解析失败：" + str(exc)) from exc
        if not isinstance(parsed, dict):
            raise ModelEndpointError("结构化感知结果必须是 JSON 对象。")
        return parsed


class CognitionOrchestrator:
    """Owns stage evolution, conflict branches, recovery and atomic persistence."""

    def __init__(self, client: OpenAICompatibleClient, ledger_path="v71_runs/cognition_memory.json"):
        self.client = client
        self.ledger_path = Path(ledger_path).expanduser()
        self.engine = V71Engine()
        self._load()

    @staticmethod
    def _stage(raw):
        evidence = tuple(Evidence(**item) for item in raw.get("evidence", []))
        return Stage(
            object_id=raw["object_id"],
            stage_index=raw["stage_index"],
            parent_stage_id=raw.get("parent_stage_id"),
            stage_id=raw["stage_id"],
            evidence=evidence,
            xiang=XiangState(**raw.get("xiang", {})),
            shu=ShuState(**raw.get("shu", {})),
            li=LiState(**raw.get("li", {})),
            branch_ids=tuple(raw.get("branch_ids", ())),
            created_at=raw["created_at"],
        )

    def _load(self):
        if not self.ledger_path.is_file():
            return
        data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        if data.get("schema") not in (1, 2):
            raise ValueError("不支持的 V71 记忆文件版本")
        for object_id, raw in data.get("objects", {}).items():
            history = self.engine.histories.setdefault(object_id, ObjectHistory(object_id))
            history.stages = [self._stage(item) for item in raw.get("stages", [])]
            history.branches = {
                branch_id: [self._stage(item) for item in stages]
                for branch_id, stages in raw.get("branches", {}).items()
            }

    def _save(self):
        objects = {}
        for object_id, history in self.engine.histories.items():
            objects[object_id] = {
                "stages": [asdict(stage) for stage in history.stages],
                "branches": {
                    branch_id: [asdict(stage) for stage in stages]
                    for branch_id, stages in history.branches.items()
                },
            }
        payload = json.dumps({"schema": 2, "objects": objects}, ensure_ascii=False, indent=2)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(prefix=self.ledger_path.name + ".", dir=str(self.ledger_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_path, self.ledger_path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    @staticmethod
    def _strings(value) -> list[str]:
        if not isinstance(value, list):
            return []
        return list(dict.fromkeys(str(item).strip() for item in value if str(item).strip()))

    @staticmethod
    def _prior_context(previous: Stage | None) -> dict:
        if previous is None:
            return {}
        features = previous.xiang.features or {}
        return {
            "stage_id": previous.stage_id,
            "evidence_ids": list(previous.xiang.evidence_ids),
            "observations": list(previous.xiang.observations),
            "hypotheses": list(features.get("hypotheses", [])),
            "counterevidence": list(features.get("counterevidence", [])),
            "confidence": previous.li.confidence,
        }

    def observe(self, object_id: str, text: str, language="zh") -> Stage:
        if not object_id.strip():
            raise ValueError("object_id 不能为空")
        if not text.strip():
            raise ValueError("输入内容不能为空")

        history = self.engine.histories.get(object_id)
        previous = history.current if history else None
        parsed = self.client.extract(text, language, self._prior_context(previous))
        try:
            confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.5))))
        except (TypeError, ValueError):
            confidence = 0.5

        observations = self._strings(parsed.get("observations")) or [text.strip()]
        relations = self._strings(parsed.get("relations"))
        hypotheses = self._strings(parsed.get("hypotheses"))
        counterevidence = self._strings(parsed.get("counterevidence"))
        uncertainties = self._strings(parsed.get("uncertainties"))
        quantities = parsed.get("quantities") if isinstance(parsed.get("quantities"), dict) else {}
        contradictions = parsed.get("contradictions")
        if not isinstance(contradictions, list):
            contradictions = []
        normalized_conflicts = []
        for item in contradictions:
            if isinstance(item, str) and item.strip():
                normalized_conflicts.append({"target": "prior judgment", "reason": item.strip()})
            elif isinstance(item, dict) and str(item.get("reason", "")).strip():
                normalized_conflicts.append({
                    "target": str(item.get("target", "prior judgment")),
                    "reason": str(item["reason"]).strip(),
                })

        evidence_metadata = {
            "observations": observations,
            "relations": relations,
            "quantities": quantities,
            "hypotheses": hypotheses,
            "counterevidence": counterevidence,
            "contradictions": normalized_conflicts,
            "uncertainties": uncertainties,
        }
        evidence = Evidence(
            content=text,
            language=language,
            source="local-llm-structured-perception",
            confidence=confidence,
            metadata=evidence_metadata,
        )
        stage = self.engine.ingest(object_id, evidence)

        # Xiang: retain evidence-linked observations, hypotheses and uncertainty separately.
        all_observations, all_relations, all_hypotheses = [], [], []
        all_counterevidence, all_uncertainties, all_conflicts = [], [], []
        quantity_history: dict[str, list[dict]] = {}
        for item in stage.evidence:
            metadata = item.metadata or {}
            all_observations.extend(metadata.get("observations", [item.content]))
            all_relations.extend(metadata.get("relations", []))
            all_hypotheses.extend(metadata.get("hypotheses", []))
            all_counterevidence.extend(metadata.get("counterevidence", []))
            all_uncertainties.extend(metadata.get("uncertainties", []))
            all_conflicts.extend(metadata.get("contradictions", []))
            for key, value in (metadata.get("quantities") or {}).items():
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                quantity_history.setdefault(str(key), []).append({
                    "evidence_id": item.evidence_id, "value": numeric, "created_at": item.created_at
                })

        unique = lambda values: list(dict.fromkeys(str(value) for value in values if str(value).strip()))
        xiang = XiangState(
            observations=tuple(unique(all_observations)),
            evidence_ids=stage.xiang.evidence_ids,
            features={
                **stage.xiang.features,
                "relations": unique(all_relations),
                "hypotheses": unique(all_hypotheses),
                "counterevidence": unique(all_counterevidence),
                "uncertainties": unique(all_uncertainties),
                "contradictions": all_conflicts,
                "quantity_history": quantity_history,
            },
        )

        # Shu: recompute evidence statistics and preserve each numeric observation as a series.
        confidence_sum = sum(item.confidence for item in stage.evidence)
        mean_confidence = confidence_sum / len(stage.evidence) if stage.evidence else 0.0
        shu_values = {
            "evidence_count": float(len(stage.evidence)),
            "mean_confidence": mean_confidence,
            "hypothesis_count": float(len(unique(all_hypotheses))),
            "counterevidence_count": float(len(unique(all_counterevidence))),
            "conflict_count": float(len(all_conflicts)),
        }
        for key, series in quantity_history.items():
            if series:
                shu_values["latest_quantity:" + key] = series[-1]["value"]
        shu = ShuState(values=shu_values, evidence_count=len(stage.evidence))

        # Li: facts are not upgraded from hypotheses; unresolved alternatives remain visible.
        judgments = ["暂定假设：" + item for item in unique(all_hypotheses)]
        if all_conflicts:
            judgments.extend("潜在冲突：" + item["target"] + " — " + item["reason"] for item in all_conflicts)
        if all_counterevidence:
            judgments.append("待解释的反证：" + "；".join(unique(all_counterevidence)))
        if all_uncertainties:
            judgments.append("不确定性：" + "；".join(unique(all_uncertainties)))
        if not judgments:
            judgments.append("证据不足：当前不形成确定判断")
        rationale = tuple(
            ["观察：" + item for item in unique(all_observations)]
            + ["关系：" + item for item in unique(all_relations)]
            + ["假设：" + item for item in unique(all_hypotheses)]
            + ["反证：" + item for item in unique(all_counterevidence)]
        )
        has_conflict = bool(normalized_conflicts or counterevidence)
        branch_ids = stage.branch_ids
        enriched = replace(
            stage,
            xiang=xiang,
            shu=shu,
            li=LiState("；".join(judgments), confidence, rationale),
            branch_ids=branch_ids,
        )

        # Create a genuine retained alternative path only when the model explicitly reports
        # counterevidence or a potential contradiction; ordinary change stays on the main path.
        if previous and has_conflict:
            branch_id = str(uuid4())
            branch_stage = replace(
                enriched,
                stage_id=str(uuid4()),
                parent_stage_id=previous.stage_id,
                branch_ids=(branch_id,),
                li=replace(
                    enriched.li,
                    judgment="并行冲突分支（未裁决）：" + enriched.li.judgment,
                ),
            )
            self.engine.histories[object_id].branches[branch_id] = [previous, branch_stage]
            enriched = replace(enriched, branch_ids=tuple(dict.fromkeys(branch_ids + (branch_id,))))

        self.engine.histories[object_id].stages[-1] = enriched
        self._save()
        return enriched
