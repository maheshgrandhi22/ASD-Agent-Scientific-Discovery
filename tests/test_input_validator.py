import unittest
from unittest.mock import patch

from input_validator import validate_research_question
from src.agent.discovery_agent import ScientificDiscoveryAgent


class TestResearchQuestionValidator(unittest.TestCase):
    def test_valid_question(self):
        valid, _ = validate_research_question(
            "How can AI improve drug discovery?"
        )
        self.assertTrue(valid)

    def test_empty_question(self):
        valid, message = validate_research_question("   ")
        self.assertFalse(valid)
        self.assertIn("empty", message.lower())

    def test_question_too_short(self):
        valid, _ = validate_research_question("AI?")
        self.assertFalse(valid)

    def test_question_too_long(self):
        valid, _ = validate_research_question("A" * 501)
        self.assertFalse(valid)

    def test_non_text_input(self):
        valid, message = validate_research_question(None)
        self.assertFalse(valid)
        self.assertIn("text", message.lower())

    @patch("src.agent.discovery_agent.LiteratureRetriever.search")
    def test_agent_rejects_invalid_question(self, mock_search):
        agent = ScientificDiscoveryAgent()

        with patch("builtins.print"):
            result = agent.run("AI?")

        self.assertFalse(result)
        mock_search.assert_not_called()

    @patch("src.agent.discovery_agent.LiteratureRetriever.search",
           return_value=[])
    def test_agent_accepts_valid_question(self, mock_search):
        agent = ScientificDiscoveryAgent()

        with patch("builtins.print"):
            result = agent.run(
                "How can AI improve drug discovery?"
            )

        self.assertTrue(result)

        # Hybrid retrieval performs baseline, correction, and
        # independent-evaluation searches through the ArXiv retriever.
        self.assertEqual(mock_search.call_count, 3)

        calls = mock_search.call_args_list

        # The focused baseline must include prediction and performance terms.
        baseline_expression = calls[0].kwargs["search_expression"]
        self.assertIn('all:"ai"', baseline_expression)
        self.assertIn('all:"drug"', baseline_expression)
        self.assertIn('all:"discovery"', baseline_expression)
        self.assertNotIn('all:"predictive performance"', baseline_expression)

        # Both hybrid branches must provide explicit search expressions.
        expressions = [
            call.kwargs["search_expression"]
            for call in calls[1:]
        ]

        self.assertEqual(len(expressions), 2)
        self.assertTrue(all(expression.strip() for expression in expressions))
        self.assertIn('all:"optimization"', expressions[0])
        self.assertIn('all:"validation"', expressions[1])


if __name__ == "__main__":
    unittest.main()
