
from src.agent.experiment_router import ScientificExperimentRouter


def test_disabled_router():
    result = ScientificExperimentRouter().run(
        "Molecular toxicity prediction", [], [], None,
        enabled=False
    )
    assert result["status"] == "disabled"


def test_unsupported_research_topic():
    result = ScientificExperimentRouter().run(
        "Climate change forecasting", [], [], None,
        enabled=True
    )
    assert result["status"] == "no_supported_experiment"


def test_missing_verified_evidence():
    result = ScientificExperimentRouter().run(
        "Molecular toxicity prediction", [], [], None,
        enabled=True
    )
    assert result["status"] == "skipped_insufficient_evidence"


def test_unverified_publication_rejected():
    evidence = [{
        "doi": "10.1039/d3ra07322j",
        "peer_reviewed_verified": False
    }]

    result = ScientificExperimentRouter().run(
        "Molecular toxicity prediction", [], evidence, None,
        enabled=True
    )
    assert result["status"] == "skipped_insufficient_evidence"
