from v71.core.engine import V71Engine
from v71.core.state import Evidence


def test_new_evidence_appends_stage_and_preserves_history():
    engine = V71Engine()
    first = engine.ingest("obj-1", Evidence("初始观察", language="zh"))
    second = engine.ingest("obj-1", Evidence("new observation", language="en"))

    history = engine.get_history("obj-1")
    assert len(history.stages) == 2
    assert history.stages[0] == first
    assert history.current == second
    assert second.parent_stage_id == first.stage_id
    assert second.stage_index == 1
    assert second.xiang.evidence_ids == (first.evidence[0].evidence_id, second.evidence[-1].evidence_id)


def test_shared_multilingual_ledger():
    engine = V71Engine()
    engine.ingest("shared", Evidence("中文证据", language="zh"))
    stage = engine.ingest("shared", Evidence("English evidence", language="en"))
    assert set(stage.xiang.features["languages"]) == {"zh", "en"}
    assert stage.shu.evidence_count == 2


def test_conflict_or_change_is_not_silently_overwritten():
    engine = V71Engine()
    first = engine.ingest("obj", Evidence("判断 A", language="zh"))
    second = engine.ingest("obj", Evidence("判断 B", language="zh"))
    assert first.li.judgment in second.li.judgment
    assert second.stage_index == 1
    assert len(engine.get_history("obj").stages) == 2
