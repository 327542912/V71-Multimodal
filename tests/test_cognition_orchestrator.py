from v71.cognition.orchestrator import CognitionOrchestrator

class FakeClient:
    def __init__(self):
        self.n = 0
    def extract(self, text, language="zh"):
        self.n += 1
        return {
            "observations": [text],
            "relations": ["阶段变化"],
            "quantities": {"score": self.n},
            "hypotheses": [f"暂定解释{self.n}"],
            "counterevidence": ["反向证据"] if self.n > 1 else [],
            "confidence": 0.8,
        }

def test_stage_evolution_persists_and_keeps_counterevidence(tmp_path):
    ledger = tmp_path / "memory.json"
    service = CognitionOrchestrator(FakeClient(), str(ledger))
    first = service.observe("object-1", "初始信息")
    second = service.observe("object-1", "新证据", "zh")
    assert first.stage_index == 0
    assert second.stage_index == 1
    assert second.parent_stage_id == first.stage_id
    assert "反向证据" in second.li.judgment
    assert second.branch_ids
    restored = CognitionOrchestrator(FakeClient(), str(ledger))
    history = restored.engine.get_history("object-1")
    assert len(history.stages) == 2
    assert history.current.stage_id == second.stage_id
    assert history.branches
