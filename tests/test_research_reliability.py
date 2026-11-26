from src.agent.research_reliability import doi_key, unique_publications, workflow_outcome
import pytest


def test_cross_source_doi_duplicates():
    pubmed = {"id": "pmid:123", "doi": "10.1234/ABC", "title": "Paper."}
    crossref = {"id": "https://doi.org/10.1234/abc", "title": "Paper"}
    assert unique_publications([pubmed, crossref]) == [pubmed]
    assert pubmed["id"] == "pmid:123"


def test_distinct_dois_not_merged_by_title():
    a = {"doi": "10.1234/a", "title": "Same title"}
    b = {"doi": "10.1234/b", "title": "Same title"}
    assert unique_publications([a, b]) == [a, b]


def test_identifier_fallback():
    assert doi_key({"verified_identifier": "DOI: 10.1234/ABC"}) == "10.1234/abc"
    a = {"id": "pmid:1"}
    assert unique_publications([a, a, {"id": "pmid:2"}]) == [a, {"id": "pmid:2"}]


def test_execution_failure_is_incomplete():
    assert workflow_outcome({"status": "timeout"}, {"status": "disabled"}) == "incomplete"


@pytest.mark.parametrize("status", ["failed", "blocked", "dataset_unavailable"])
def test_autonomous_failure_is_incomplete(status):
    assert workflow_outcome({"status": "success"}, {"status": status}) == "incomplete"


def test_optional_experiment_not_applicable():
    assert workflow_outcome({"status": "success"}, {"status": "disabled"}) == "completed"
    assert workflow_outcome({"status": "success"}, {"status": "no_supported_experiment"}) == "completed"
