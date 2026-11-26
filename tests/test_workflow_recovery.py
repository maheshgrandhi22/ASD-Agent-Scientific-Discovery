import pytest
from src.agent.research_session_memory import ResearchSessionMemory
from src.agent.workflow_recovery import WorkflowRecovery


def test_resume_stage_after_restart(tmp_path):
    m = ResearchSessionMemory(tmp_path)
    sid = m.create_session("Question")["session_id"]
    r = WorkflowRecovery(m, sid, "Question", [], {"model": "test"})
    assert r.stage("review", {"evidence": [1]}, lambda: {"out": 2}) == {"out": 2}
    def interrupted():
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        r.stage("execution", {}, interrupted)
    r = WorkflowRecovery(ResearchSessionMemory(tmp_path), sid, "Question", [], {"model": "test"})
    def never():
        raise AssertionError("completed stage rerun")
    assert r.stage("review", {"evidence": [1]}, never) == {"out": 2}
    assert r.stage("execution", {}, lambda: {"status": "success"})["status"] == "success"
    assert any(e["event"] == "Checkpoint reused" for e in m.get_session(sid)["events"])


def test_failed_status_never_cached(tmp_path):
    m = ResearchSessionMemory(tmp_path)
    sid = m.create_session("Question")["session_id"]
    r = WorkflowRecovery(m, sid, "Question", [], {})
    ok = lambda out: out["status"] == "success"
    assert r.stage("execution", {}, lambda: {"status": "failed"}, completed=ok)["status"] == "failed"
    assert r.checkpoints.read("execution") is None
    assert r.stage("execution", {}, lambda: {"status": "success"}, completed=ok)["status"] == "success"


def test_input_and_evidence_changes_fail_closed(tmp_path):
    m = ResearchSessionMemory(tmp_path)
    sid = m.create_session("Question")["session_id"]
    r = WorkflowRecovery(m, sid, "Question", [], {"model": "a"})
    r.stage("review", [1], lambda: {"out": 1})
    with pytest.raises(ValueError, match="inputs changed"):
        r.stage("review", [2], lambda: None)
    with pytest.raises(ValueError, match="inputs changed"):
        WorkflowRecovery(m, sid, "Question", [], {"model": "b"})
    with pytest.raises(ValueError, match="original research question"):
        WorkflowRecovery(m, sid, "Other", [], {"model": "a"})


def test_completed_session_not_resumed(tmp_path):
    m = ResearchSessionMemory(tmp_path)
    sid = m.create_session("Question")["session_id"]
    m.update_session(sid, {"status": "completed"})
    with pytest.raises(ValueError, match="restore its report"):
        WorkflowRecovery(m, sid, "Question", [], {})
