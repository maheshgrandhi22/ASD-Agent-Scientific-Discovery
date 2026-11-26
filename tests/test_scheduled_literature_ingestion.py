from unittest.mock import Mock
import json
from scripts.scheduled_literature_ingestion import run_cycle, write_status


def test_verified_upsert_and_rejected_and_duplicate():
    a, b, store = Mock(), Mock(), Mock()
    a.search.return_value = [{"id": "a", "doi": "10.1/A"}, {"id": "b"}]
    b.search.return_value = [{"id": "c", "doi": "https://doi.org/10.1/a"}]
    store.add_papers.side_effect = [1, ValueError("Publication provider verification failed.")]
    result = run_cycle({"arXiv": a, "PubMed": b}, store, ["toxicity"], 3)
    assert result["status"] == "completed"
    assert result["sources"]["arXiv"]["upserted"] == 1
    assert result["sources"]["arXiv"]["rejected"] == 1
    assert result["sources"]["PubMed"]["duplicates"] == 1
    assert store.add_papers.call_count == 2
    a.search.assert_called_once_with("toxicity", max_results=3, recent=True)


def test_source_retry_and_isolation():
    a, b, store, sleep = Mock(), Mock(), Mock(), Mock()
    a.search.side_effect = [TimeoutError("temporary"), TimeoutError("still unavailable")]
    b.search.return_value = [{"id": "b"}]
    store.add_papers.return_value = 1
    result = run_cycle({"arXiv": a, "PubMed": b}, store, ["toxicity"], sleep=sleep)
    assert result["status"] == "partial"
    assert result["sources"]["arXiv"]["errors"] == 1
    assert result["sources"]["PubMed"]["upserted"] == 1
    sleep.assert_called_once_with(4)


def test_retry_success_and_status_history(tmp_path):
    a, store = Mock(), Mock()
    a.search.side_effect = [TimeoutError(), []]
    result = run_cycle({"arXiv": a}, store, ["test"], sleep=Mock())
    assert result["status"] == "completed"
    assert store.add_papers.call_count == 0
    path = tmp_path / "status.json"
    write_status(result, path)
    write_status(result, path)
    assert json.loads(path.read_text())["status"] == "completed"
    assert len((tmp_path / "literature_ingestion_history.jsonl").read_text().splitlines()) == 2


def test_storage_failure_not_reported_as_upsert():
    source, store = Mock(), Mock()
    source.search.return_value = [{"id": "x"}]
    store.add_papers.side_effect = RuntimeError("database unavailable")
    result = run_cycle({"PubMed": source}, store, ["test"])
    assert result["status"] == "partial"
    assert result["sources"]["PubMed"]["upserted"] == 0
    assert result["sources"]["PubMed"]["errors"] == 1
