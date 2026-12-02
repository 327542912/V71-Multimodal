from v71.cognition.orchestrator import CognitionOrchestrator


class FakeClient:
    def __init__(self):
        self.calls = []

    def extract(self, text, language="zh", prior_context=None):
        self.calls.append(prior_context or {})
        n = len(self.calls)
        return {
            "observations": [text],
            "relations": ["阶段变化"],
            "quantities": {"score": n},
            "hypotheses": [f"暂定解释{n}"],
            "counterevidence": ["反向证据"] if n > 1 else [],
            "contradictions": [{"target": "暂定解释1", "reason": "新证据与旧假设不一致"}] if n > 1 else [],
            "uncertainties": ["缺少独立验证"],
            "confidence": 0.8,
        }


def test_stage_evolution_persists_and_restores_conflict_branch(tmp_path):
    ledger = tmp_path / "memory.json"
    client = FakeClient()
    service = CognitionOrchestrator(client, str(ledger))
    first = service.observe("object-1", "初始信息")
    second = service.observe("object-1", "新证据", "zh")

    assert first.stage_index == 0
    assert second.stage_index == 1
    assert second.parent_stage_id == first.stage_id
    assert "暂定假设：" in second.li.judgment
    assert "潜在冲突：" in second.li.judgment
    assert "待解释的反证：" in second.li.judgment
    assert second.branch_ids
    assert client.calls[1]["stage_id"] == first.stage_id
    assert client.calls[1]["hypotheses"] == ["暂定解释1"]

    restored = CognitionOrchestrator(FakeClient(), str(ledger))
    history = restored.engine.get_history("object-1")
    assert len(history.stages) == 2
    assert history.current.stage_id == second.stage_id
    assert history.branches
    branch = next(iter(history.branches.values()))
    assert len(branch) == 2
    assert branch[0].stage_id == first.stage_id
    assert branch[1].branch_ids


def test_normal_evolution_does_not_create_conflict_branch(tmp_path):
    class NoConflictClient:
        def extract(self, text, language="zh", prior_context=None):
            return {"observations": [text], "hypotheses": [], "counterevidence": [],
                    "contradictions": [], "uncertainties": [], "confidence": 0.7}

    service = CognitionOrchestrator(NoConflictClient(), str(tmp_path / "memory.json"))
    service.observe("object-2", "初始状态")
    second = service.observe("object-2", "状态发生变化")
    assert second.stage_index == 1
    assert second.branch_ids == ()
    assert service.engine.get_history("object-2").branches == {}


def test_quantities_keep_history_instead_of_overwriting(tmp_path):
    client = FakeClient()
    service = CognitionOrchestrator(client, str(tmp_path / "memory.json"))
    service.observe("object-3", "第一次")
    second = service.observe("object-3", "第二次")
    series = second.xiang.features["quantity_history"]["score"]
    assert [item["value"] for item in series] == [1.0, 2.0]
