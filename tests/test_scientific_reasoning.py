from unittest.mock import Mock, patch
from src.agent.findings_analyzer import FindingsAnalyzer
from src.agent.agent_roles import HypothesisGenerator


def test_technical_findings_prioritized():
    abstract = ("Toxicity is important. Toxicity costs are substantial. Toxicity is a challenge. "
                "We trained an ensemble using molecular descriptors and feature selection. "
                "The model achieved AUROC of 87.76% on external validation. "
                "A limitation is dataset provenance bias.")
    findings = FindingsAnalyzer()._extract_findings(abstract, {"toxicity"})
    assert len(findings) == 3
    assert any("87.76%" in f for f in findings)
    assert any("descriptors" in f for f in findings)
    assert any("bias" in f for f in findings)
    assert all(f in abstract for f in findings)


def test_unrelated_abstract_fallback():
    assert FindingsAnalyzer()._extract_findings("First sentence. Second sentence.", {"toxicity"}) == ["First sentence."]
    assert FindingsAnalyzer()._extract_findings("", {"toxicity"}) == []


def test_summary_covers_multiple_papers():
    papers = [{"title": str(i), "abstract": "A test.", "key_findings": [f"Paper {i} result {j}." for j in range(3)]} for i in range(3)]
    summary = FindingsAnalyzer().create_research_summary("Research question", papers)["summary"]
    assert all(f"Paper {i} result 0." in summary for i in range(3))


def test_hypothesis_prompt_carries_technical_context():
    client = Mock()
    client.generate_text.return_value = "Test whether the ensemble improves holdout AUROC versus a baseline."
    paper = {"paper_id": "p1", "title": "Scientific paper", "abstract": "External validation AUROC 0.8.", "key_findings": ["A model was trained.", "Descriptors and cross-validation were used."]}
    with patch("src.agent.agent_roles.PublicationVerifier.is_verified_record", return_value=True):
        result = HypothesisGenerator(client).generate("Predict toxicity", {"evidence": [paper]})
    prompt = client.generate_text.call_args.args[0]
    assert "External validation AUROC 0.8." in prompt
    assert "Descriptors and cross-validation" in prompt
    assert "measurable outcome" in prompt
    assert result["hypotheses"][0]["supporting_paper_id"] == "p1"
    assert result["hypotheses"][0]["validation_status"] == "not experimentally validated"
