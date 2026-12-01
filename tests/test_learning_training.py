from datetime import datetime, timezone, timedelta
from v71.learning.review import LearningItem, LearningPlanner
from v71.knowledge.truth import ClaimRecord, ClaimEvidence
from v71.training.ngram import NGramLanguageModel
from v71.training.adaptive import AdaptiveTrainingController, AdaptiveConfig

def test_review_schedule_and_prerequisite_preview():
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    a = LearningItem("a", "基础", mastery=0.8)
    a.record_result(0.95, base)
    b = LearningItem("b", "进阶", prerequisites=("a",))
    planner = LearningPlanner([a, b])
    assert "b" in planner.next_session()["preview"]
    assert [x.item_id for x in planner.due_reviews(base + timedelta(days=2))] == ["a"]

def test_truth_review_preserves_support_and_refutation():
    claim = ClaimRecord("c1", "claim")
    claim.add(ClaimEvidence("e1", "support", "supports", "source-a", 0.9, 0.9, 0.9, True))
    claim.add(ClaimEvidence("e2", "refute", "refutes", "source-b", 0.9, 0.9, 0.9, True))
    result = claim.assess()
    assert result["status"] == "contested"
    assert len(claim.evidence) == 2

def test_ngram_train_save_resume(tmp_path):
    path = tmp_path / "model.json"
    model = NGramLanguageModel(order=3)
    model.train(["hello world", "hello there"], path)
    loaded = NGramLanguageModel.load(path)
    assert loaded.documents_seen == 2
    assert loaded.predict_next(["hello"])
    assert " " in loaded.generate("hello", 2)

def test_adaptive_controller_changes_learning_rates():
    class P:
        def __init__(self): self.param_groups = [{"lr": 0.001, "v71_level": "xiang"}, {"lr": 0.002, "v71_level": "li"}]
    optimizer = P()
    controller = AdaptiveTrainingController(optimizer, AdaptiveConfig(patience=1, warmup_steps=1))
    first = controller.step(1.0)
    second = controller.step(1.5)
    assert second["xiang"] < first["xiang"]
