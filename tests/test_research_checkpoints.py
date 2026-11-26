import json
from datetime import datetime, timezone
import pytest
from src.agent.research_session_memory import ResearchSessionMemory
from src.agent.research_checkpoints import ResearchCheckpoints, bounded_research_context
from src.agent.publication_verifier import PublicationVerifier


def setup(tmp_path):
    memory = ResearchSessionMemory(tmp_path)
    sid = memory.create_session('Test question')['session_id']
    return memory, sid


def test_checkpoint_survives_restart_and_skips_completed(tmp_path):
    memory, sid = setup(tmp_path)
    first = ResearchCheckpoints(memory, sid)
    assert first.run_stage('review', {'q': 'Test question'}, lambda: {'papers': ['a']}) == ({'papers': ['a']}, False)
    restarted = ResearchCheckpoints(ResearchSessionMemory(tmp_path), sid)
    def never():
        raise AssertionError('completed stage must not rerun')
    assert restarted.run_stage('review', {'q': 'Test question'}, never) == ({'papers': ['a']}, True)


def test_changed_inputs_and_corruption_rejected(tmp_path):
    memory, sid = setup(tmp_path)
    runner = ResearchCheckpoints(memory, sid)
    runner.run_stage('review', {'q': 1}, lambda: 2)
    with pytest.raises(ValueError, match='inputs changed'):
        runner.run_stage('review', {'q': 2}, lambda: 3)
    p = runner.directory / 'review.json'
    item = json.loads(p.read_text(encoding='utf-8'))
    item['output'] = 99
    p.write_text(json.dumps(item), encoding='utf-8')
    with pytest.raises(ValueError, match='damaged'):
        runner.read('review')


def test_failed_stage_is_not_cached(tmp_path):
    memory, sid = setup(tmp_path)
    runner = ResearchCheckpoints(memory, sid)
    def fail():
        raise RuntimeError('interrupted')
    with pytest.raises(RuntimeError):
        runner.run_stage('experiment', {}, fail)
    assert runner.read('experiment') is None
    assert runner.run_stage('experiment', {}, lambda: {'status': 'success'})[1] is False


def test_simulated_multiday_resume_and_isolation(tmp_path, monkeypatch):
    import src.agent.research_checkpoints as mod
    memory, sid = setup(tmp_path)
    class Clock(datetime):
        day = 1
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 11, cls.day, tzinfo=timezone.utc)
    monkeypatch.setattr(mod, 'datetime', Clock)
    runner = ResearchCheckpoints(memory, sid)
    runner.run_stage('review', {}, lambda: {'citation': 'doi:example'})
    Clock.day = 4
    resumed = ResearchCheckpoints(ResearchSessionMemory(tmp_path), sid)
    previous, reused = resumed.run_stage('review', {}, lambda: None)
    assert reused and previous['citation'] == 'doi:example'
    resumed.run_stage('hypothesis', previous, lambda: {'candidate': 'test'})
    assert resumed.read('review')['completed_at'].startswith('2026-11-01')
    assert resumed.read('hypothesis')['completed_at'].startswith('2026-11-04')
    other = memory.create_session('Other question')['session_id']
    assert ResearchCheckpoints(memory, other).read('review') is None


def test_context_budget_and_citations(monkeypatch):
    monkeypatch.setattr(PublicationVerifier, 'is_verified_record', staticmethod(lambda p: p.get('verified') is True))
    papers = [{'id': 'p1', 'title': 'Study', 'verified': True,
               'key_findings': ['Short finding', '\u2603' * 5000]},
              {'id': 'p2', 'title': 'Unverified', 'verified': False}]
    hypotheses = [{'supporting_paper_id': 'p1', 'hypothesis': 'Test hypothesis'},
                  {'supporting_paper_id': 'p2', 'hypothesis': 'Unverified hypothesis'}]
    value = bounded_research_context('Question', papers, hypotheses, max_bytes=600)
    assert len(value.encode('utf-8')) <= 600
    ctx = json.loads(value)
    assert ctx['evidence'][0]['paper_id'] == 'p1'
    assert ctx['evidence'][0]['findings'] == ['Short finding']
    assert ctx['evidence'][0]['findings_omitted'] == 1
    assert ctx['hypotheses'][0]['supporting_paper_id'] == 'p1'
    assert 'Unverified' not in value


def test_invalid_stage_and_oversized_question(tmp_path):
    memory, sid = setup(tmp_path)
    runner = ResearchCheckpoints(memory, sid)
    with pytest.raises(ValueError):
        runner.read('../escape')
    with pytest.raises(ValueError):
        bounded_research_context('a' * 1000, [], max_bytes=256)
