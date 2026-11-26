
import unittest
from unittest.mock import Mock

import requests

from src.agent.multi_source_literature_retriever import (
    MultiSourceLiteratureRetriever,
)


class TestMultiSourceLiteratureRetriever(unittest.TestCase):
    def setUp(self):
        self.arxiv = Mock()
        self.pubmed = Mock()
        self.retriever = MultiSourceLiteratureRetriever(
            arxiv=self.arxiv,
            pubmed=self.pubmed,
        )

    def test_empty_query_is_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search(" ")

    def test_invalid_limit_is_rejected(self):
        for value in (0, -1, True, 1.5, "3"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.retriever.search("AI discovery", value)

    def test_results_from_both_sources_are_normalized(self):
        self.arxiv.search.return_value = [
            {
                "id": "http://arxiv.org/abs/1234.5678",
                "title": "AI Research",
                "summary": "An arXiv abstract.",
                "authors": ["A. Researcher"],
                "published": "2026-01-01",
            }
        ]
        self.pubmed.search.return_value = [
            {
                "id": "PMID:12345",
                "title": "Medical AI",
                "abstract": "A PubMed abstract.",
                "authors": ["B. Researcher"],
                "published": "2025",
                "url": "https://pubmed.ncbi.nlm.nih.gov/12345/",
                "source": "PubMed",
            }
        ]

        papers = self.retriever.search("AI discovery", max_results=5)

        self.assertEqual(len(papers), 2)
        self.assertEqual(papers[0]["abstract"], "An arXiv abstract.")
        self.assertEqual(papers[0]["source"], "arXiv")
        self.assertEqual(papers[1]["abstract"], "A PubMed abstract.")
        self.assertEqual(papers[1]["source"], "PubMed")
        self.assertTrue(papers[0]["url"].startswith("http"))

    def test_one_source_failure_preserves_other_results(self):
        self.arxiv.search.side_effect = requests.ConnectionError("offline")
        self.pubmed.search.return_value = [
            {
                "id": "PMID:123",
                "title": "PubMed paper",
                "abstract": "A scientific abstract.",
            }
        ]

        papers = self.retriever.search("science")

        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0]["source"], "PubMed")

    def test_all_sources_failing_raises_error(self):
        self.arxiv.search.side_effect = requests.ConnectionError("offline")
        self.pubmed.search.side_effect = requests.Timeout("timed out")

        with self.assertRaisesRegex(RuntimeError, "All literature sources"):
            self.retriever.search("science")

    def test_result_limit_is_applied(self):
        self.arxiv.search.return_value = [
            {"id": "arxiv-1", "title": "Paper 1"},
            {"id": "arxiv-2", "title": "Paper 2"},
        ]
        self.pubmed.search.return_value = [
            {"id": "PMID:3", "title": "Paper 3"}
        ]

        papers = self.retriever.search("science", max_results=2)

        self.assertEqual(len(papers), 2)

    def test_doi_bearing_pubmed_records_are_not_starved_by_arxiv_limit(self):
        self.arxiv.search.return_value = [
            {"id": f"arxiv-{index}", "title": f"arXiv paper {index}"}
            for index in range(3)
        ]
        self.pubmed.search.return_value = [
            {
                "id": "PMID:12345",
                "pmid": "12345",
                "doi": "10.1234/pubmed.paper",
                "title": "PubMed journal article",
                "abstract": "A journal article with a DOI.",
            }
        ]

        papers = self.retriever.search("AI discovery", max_results=3)

        self.assertEqual(len(papers), 3)
        self.assertEqual(papers[0]["source"], "PubMed")
        self.assertEqual(papers[0]["doi"], "10.1234/pubmed.paper")

    def test_doi_bearing_arxiv_records_are_prioritised(self):
        self.arxiv.search.return_value = [
            {"id": "arxiv-no-doi", "title": "No DOI"},
            {
                "id": "arxiv-with-doi",
                "title": "Journal-linked preprint",
                "doi": "10.1234/arxiv.journal",
            },
        ]
        self.pubmed.search.return_value = []

        papers = self.retriever.search("AI discovery", max_results=1)

        self.assertEqual(papers[0]["doi"], "10.1234/arxiv.journal")


if __name__ == "__main__":
    unittest.main()


class TestHybridLiteratureRetrieval(unittest.TestCase):

    def setUp(self):
        self.arxiv = Mock()
        self.pubmed = Mock()
        self.retriever = MultiSourceLiteratureRetriever(
            arxiv=self.arxiv,
            pubmed=self.pubmed,
        )

    def test_runs_baseline_correction_and_evaluation_for_both_sources(self):
        self.arxiv.search.return_value = []
        self.pubmed.search.return_value = []

        self.retriever.search("machine learning prediction refinement")

        self.assertEqual(self.arxiv.search.call_count, 3)
        self.assertEqual(self.pubmed.search.call_count, 3)

        # All six source calls now use explicit Boolean expressions.
        for call in self.arxiv.search.call_args_list:
            self.assertTrue(call.kwargs["search_expression"].strip())

        for call in self.pubmed.search.call_args_list:
            self.assertTrue(call.kwargs["search_expression"].strip())

        # Baseline discovery must require predictive and performance concepts.
        baseline_arxiv = (
            self.arxiv.search.call_args_list[0]
            .kwargs["search_expression"]
        )
        baseline_pubmed = (
            self.pubmed.search.call_args_list[0]
            .kwargs["search_expression"]
        )

        self.assertIn('all:"prediction error"', baseline_arxiv)
        self.assertIn('all:"predictive performance"', baseline_arxiv)
        self.assertIn('"prediction error"[Title/Abstract]', baseline_pubmed)
        self.assertIn('"predictive performance"[Title/Abstract]', baseline_pubmed)

    def test_arxiv_correction_requires_ml_prediction_and_correction_terms(self):
        expressions = self.retriever._build_search_expressions(
            "machine learning prediction refinement"
        )
        expression = expressions["correction"]["arXiv"]

        self.assertIn('all:"machine learning"', expression)
        self.assertIn('all:"neural network"', expression)
        self.assertIn('all:"prediction"', expression)
        self.assertIn('all:"bias correction"', expression)
        self.assertIn('(all:"recalibration" AND', expression)
        self.assertNotIn('OR all:"recalibrates"', expression)
        self.assertNotIn('OR all:"recalibrated"', expression)
        self.assertIn('all:"incremental update"', expression)
        self.assertNotIn('all:"residual learning"', expression)
        self.assertNotIn('all:"error reduction"', expression)

    def test_arxiv_evaluation_requires_ml_prediction_and_holdout_terms(self):
        expressions = self.retriever._build_search_expressions(
            "machine learning prediction refinement"
        )
        expression = expressions["independent_evaluation"]["arXiv"]

        self.assertIn('all:"machine learning"', expression)
        self.assertIn('all:"neural network"', expression)
        self.assertIn('all:"prediction"', expression)
        self.assertIn('all:"holdout"', expression)
        self.assertIn('all:"independent test"', expression)
        self.assertIn('all:"external test"', expression)
        self.assertNotIn("independenttest", expression)

    def test_pubmed_correction_requires_ml_prediction_and_correction_terms(self):
        expressions = self.retriever._build_search_expressions(
            "machine learning prediction refinement"
        )
        expression = expressions["correction"]["PubMed"]

        self.assertIn('"machine learning"[Title/Abstract]', expression)
        self.assertIn('"neural network"[Title/Abstract]', expression)
        self.assertIn('"prediction"[Title/Abstract]', expression)
        self.assertIn('"bias correction"[Title/Abstract]', expression)
        self.assertIn('"recalibration"[Title/Abstract]', expression)
        self.assertNotIn('"recalibrates"[Title/Abstract]', expression)
        self.assertNotIn('"recalibrated"[Title/Abstract]', expression)
        self.assertNotIn('"residual learning"[Title/Abstract]', expression)
        self.assertNotIn('"error reduction"[Title/Abstract]', expression)
        self.assertIn('"incremental update"[Title/Abstract]', expression)

    def test_pubmed_evaluation_requires_ml_prediction_and_holdout_terms(self):
        expressions = self.retriever._build_search_expressions(
            "machine learning prediction refinement"
        )
        expression = expressions["independent_evaluation"]["PubMed"]

        self.assertIn('"machine learning"[Title/Abstract]', expression)
        self.assertIn('"neural network"[Title/Abstract]', expression)
        self.assertIn('"prediction"[Title/Abstract]', expression)
        self.assertIn('"holdout"[Title/Abstract]', expression)
        self.assertIn('"independent test"[Title/Abstract]', expression)
        self.assertIn('"external test"[Title/Abstract]', expression)
        self.assertNotIn("independenttest", expression)

    def test_correction_query_requires_ml_context_not_only_prediction_error(self):
        expressions = self.retriever._build_search_expressions(
            "machine learning prediction refinement"
        )
        expression = expressions["correction"]["arXiv"]

        # The ML-model group is mandatory and AND-connected to prediction
        # and correction concepts. A paper about human sensory adaptation
        # alone should not satisfy this Boolean expression.
        self.assertIn(
            '(all:"machine learning" OR all:"neural network" '
            'OR all:"predictive model" OR all:"regression model")',
            expression,
        )
        self.assertIn(" AND ", expression)
        self.assertIn('all:"prediction"', expression)
        self.assertIn('(all:"recalibration" AND', expression)
        self.assertNotIn('OR all:"recalibrated"', expression)
        self.assertNotIn('all:"residual learning"', expression)
        self.assertNotIn('all:"error reduction"', expression)


    def test_same_doi_from_different_sources_is_merged(self):
        self.arxiv.search.side_effect = [
            [{
                "id": "https://arxiv.org/abs/1234.5678",
                "title": "Prediction Refinement Study",
                "doi": "https://doi.org/10.1234/Example",
                "abstract": "Original abstract.",
            }],
            [{
                "id": "https://arxiv.org/abs/1234.5678",
                "title": "Prediction Refinement Study",
                "doi": "10.1234/example",
                "abstract": "Repeated abstract.",
            }],
            [],
        ]

        self.pubmed.search.side_effect = [
            [{
                "id": "PMID:12345",
                "pmid": "12345",
                "title": "Prediction Refinement Study",
                "doi": "10.1234/EXAMPLE",
                "abstract": "PubMed abstract.",
                "source": "PubMed",
            }],
            [],
            [],
        ]

        papers = self.retriever.search("prediction refinement", 5)

        self.assertEqual(len(papers), 1)
        self.assertEqual(
            papers[0]["retrieval_strategies"],
            ["baseline", "correction"],
        )
        self.assertEqual(
            papers[0]["sources"],
            ["arXiv", "PubMed"],
        )
        self.assertEqual(papers[0]["abstract"], "Original abstract.")

    def test_same_title_without_doi_is_merged_across_sources(self):
        self.arxiv.search.side_effect = [
            [{
                "id": "arxiv-record-1",
                "title": "A Study of Prediction Correction",
            }],
            [],
            [],
        ]

        self.pubmed.search.side_effect = [
            [{
                "id": "PMID:98765",
                "title": "A Study of Prediction Correction",
                "source": "PubMed",
            }],
            [],
            [],
        ]

        papers = self.retriever.search("prediction correction", 5)

        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0]["sources"], ["arXiv", "PubMed"])

    def test_different_dois_with_same_title_are_not_merged(self):
        self.arxiv.search.side_effect = [
            [{
                "id": "arxiv-record-1",
                "title": "Prediction Correction Study",
                "doi": "10.1234/first",
            }],
            [],
            [],
        ]

        self.pubmed.search.side_effect = [
            [{
                "id": "PMID:111",
                "title": "Prediction Correction Study",
                "doi": "10.1234/second",
                "source": "PubMed",
            }],
            [],
            [],
        ]

        papers = self.retriever.search("prediction correction", 5)

        self.assertEqual(len(papers), 2)

    def test_partial_hybrid_branch_failure_preserves_results(self):
        self.arxiv.search.side_effect = [
            [{"id": "arxiv-1", "title": "Useful baseline result"}],
            requests.ConnectionError("correction branch offline"),
            [],
        ]
        self.pubmed.search.side_effect = [[], [], []]

        papers = self.retriever.search("scientific prediction", 5)

        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0]["title"], "Useful baseline result")
        self.assertEqual(papers[0]["retrieval_strategies"], ["baseline"])

class TestHybridStrategySelection(unittest.TestCase):
    def test_hybrid_results_are_not_crowded_out_by_baseline_doi_results(self):
        from unittest.mock import Mock

        from src.agent.multi_source_literature_retriever import (
            MultiSourceLiteratureRetriever,
        )

        arxiv = Mock()
        pubmed = Mock()
        pubmed.search.return_value = []
        arxiv.search.side_effect = [
            [
                {
                    "id": f"baseline-{index}",
                    "title": f"Baseline paper {index}",
                    "doi": f"10.1000/baseline-{index}",
                }
                for index in range(5)
            ],
            [
                {
                    "id": "correction-1",
                    "title": "Correction-focused paper",
                    "doi": "10.1000/correction-1",
                }
            ],
            [
                {
                    "id": "evaluation-1",
                    "title": "Independent evaluation paper",
                    "doi": "10.1000/evaluation-1",
                }
            ],
        ]

        retriever = MultiSourceLiteratureRetriever(
            arxiv=arxiv,
            pubmed=pubmed,
        )
        results = retriever.search("machine learning prediction", max_results=5)

        self.assertEqual(len(results), 5)
        strategies = {
            strategy
            for paper in results
            for strategy in paper.get("retrieval_strategies", [])
        }

        self.assertIn("correction", strategies)
        self.assertIn("independent_evaluation", strategies)
        self.assertIn("baseline", strategies)

    def test_baseline_results_remain_available_when_hybrid_branches_are_empty(self):
        from unittest.mock import Mock

        from src.agent.multi_source_literature_retriever import (
            MultiSourceLiteratureRetriever,
        )

        arxiv = Mock()
        pubmed = Mock()
        arxiv.search.side_effect = [
            [
                {
                    "id": "baseline-arxiv",
                    "title": "Baseline ArXiv paper",
                    "doi": "10.1000/baseline-arxiv",
                }
            ],
            [],
            [],
        ]
        pubmed.search.side_effect = [
            [
                {
                    "id": "baseline-pubmed",
                    "title": "Baseline PubMed paper",
                    "doi": "10.1000/baseline-pubmed",
                }
            ],
            [],
            [],
        ]

        retriever = MultiSourceLiteratureRetriever(
            arxiv=arxiv,
            pubmed=pubmed,
        )
        results = retriever.search("machine learning prediction", max_results=5)

        self.assertEqual(len(results), 2)
        self.assertTrue(
            all(
                paper.get("retrieval_strategies") == ["baseline"]
                for paper in results
            )
        )
