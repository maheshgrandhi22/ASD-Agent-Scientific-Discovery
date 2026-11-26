
from src.agent.multi_source_literature_retriever import (
    MultiSourceLiteratureRetriever,
)


def test_different_research_questions_produce_different_queries():

    first = MultiSourceLiteratureRetriever._build_search_expressions(
        "solar panel efficiency"
    )

    second = MultiSourceLiteratureRetriever._build_search_expressions(
        "antibiotic resistance"
    )

    assert first != second

    assert "solar" in first["baseline"]["arXiv"]
    assert "antibiotic" in second["baseline"]["arXiv"]

    assert "solar" in first["baseline"]["PubMed"]
    assert "antibiotic" in second["baseline"]["PubMed"]


def test_general_scientific_queries_preserve_three_strategies():

    result = MultiSourceLiteratureRetriever._build_search_expressions(
        "climate change agriculture"
    )

    assert set(result) == {
        "baseline",
        "correction",
        "independent_evaluation",
    }

    for strategy in result.values():
        assert strategy["arXiv"]
        assert strategy["PubMed"]
        assert "climate" in strategy["arXiv"]
        assert "climate" in strategy["PubMed"]
