
import unittest
from unittest.mock import Mock, patch

import requests

from src.agent.pubmed_retriever import PubMedRetriever


class TestPubMedRetriever(unittest.TestCase):
    def setUp(self):
        self.retriever = PubMedRetriever()

    def test_empty_query_is_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search(" ")

    def test_invalid_max_results_is_rejected(self):
        for value in (0, -1, True, 1.5, "3"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.retriever.search("scientific discovery", value)

    @patch("src.agent.pubmed_retriever.requests.get")
    def test_no_search_results_returns_empty_list(self, mock_get):
        response = Mock()
        response.json.return_value = {
            "esearchresult": {"idlist": []}
        }
        response.raise_for_status.return_value = None
        mock_get.return_value = response

        result = self.retriever.search("rare topic")

        self.assertEqual(result, [])
        self.assertEqual(mock_get.call_count, 1)

    @patch("src.agent.pubmed_retriever.requests.get")
    def test_search_request_failure_is_propagated(self, mock_get):
        mock_get.side_effect = requests.ConnectionError("offline")

        with self.assertRaises(requests.ConnectionError):
            self.retriever.search("scientific discovery")

    @patch("src.agent.pubmed_retriever.requests.get")
    def test_invalid_search_response_is_rejected(self, mock_get):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {}
        mock_get.return_value = response

        with self.assertRaisesRegex(ValueError, "Invalid response"):
            self.retriever.search("scientific discovery")



    @patch("src.agent.pubmed_retriever.requests.get")
    def test_search_query_preserves_meaningful_research_terms(self, mock_get):
        response = Mock()
        response.json.return_value = {
            "esearchresult": {"idlist": []}
        }
        response.raise_for_status.return_value = None
        mock_get.return_value = response

        question = (
            "Can machine-learning-based prediction refinement reduce "
            "experimental prediction errors while maintaining reliable "
            "performance on independent holdout data?"
        )

        self.retriever.search(question)
        expression = mock_get.call_args.kwargs["params"]["term"]

        for term in (
            "machine", "learning", "prediction", "refinement",
            "reduce", "experimental", "errors", "maintaining",
            "reliable", "performance", "independent", "holdout", "data"
        ):
            with self.subTest(term=term):
                self.assertIn(f'"{term}"[Title/Abstract]', expression)

        self.assertNotIn('"can"[Title/Abstract]', expression)

    @patch("src.agent.pubmed_retriever.requests.get")
    def test_search_query_is_limited_to_fifteen_unique_terms(self, mock_get):
        response = Mock()
        response.json.return_value = {
            "esearchresult": {"idlist": []}
        }
        response.raise_for_status.return_value = None
        mock_get.return_value = response

        question = " ".join(f"term{index}" for index in range(1, 17))
        self.retriever.search(question)

        expression = mock_get.call_args.kwargs["params"]["term"]

        self.assertEqual(expression.count("[Title/Abstract]"), 15)
        self.assertIn('"term15"[Title/Abstract]', expression)
        self.assertNotIn('"term16"[Title/Abstract]', expression)

if __name__ == "__main__":
    unittest.main()


class TestPubMedExplicitSearchExpression(unittest.TestCase):

    @patch("src.agent.pubmed_retriever.requests.get")
    def test_explicit_search_expression_is_passed_unchanged(self, mock_get):
        response = Mock()
        response.json.return_value = {
            "esearchresult": {"idlist": []}
        }
        response.raise_for_status.return_value = None
        mock_get.return_value = response

        expression = (
            '("prediction"[Title/Abstract] OR "forecast"[Title/Abstract]) '
            'AND "bias correction"[Title/Abstract]'
        )

        PubMedRetriever().search(
            "scientific prediction",
            max_results=3,
            search_expression=expression,
        )

        self.assertEqual(
            mock_get.call_args.kwargs["params"]["term"],
            expression,
        )

    @patch("src.agent.pubmed_retriever.requests.get")
    def test_empty_explicit_expression_is_rejected(self, mock_get):
        with self.assertRaisesRegex(ValueError, "search_expression"):
            PubMedRetriever().search(
                "scientific prediction",
                search_expression=" ",
            )

        mock_get.assert_not_called()
