import unittest

import requests
from unittest.mock import Mock, patch

from src.agent.crossref_peer_review_provider import CrossrefPeerReviewProvider


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def crossref_message(message):
    return {"message": message}


class TestCrossrefPeerReviewProvider(unittest.TestCase):
    def setUp(self):
        self.paper = {
            "title": "A verified research paper",
            "doi": "10.1234/example",
        }
        self.article = {
            "DOI": "10.1234/example",
            "type": "journal-article",
            "title": ["A verified research paper"],
            "container-title": ["Journal of Verified Science"],
        }
        self.referee_report = {
            "DOI": "10.1234/review.referee",
            "relation": {
                "isReviewOf": [
                    {"id-type": "doi", "id": "10.1234/example"}
                ]
            },
            "review": {
                "stage": "pre-publication",
                "type": "referee-report",
            },
        }
        self.editor_report = {
            "DOI": "10.1234/review.editor",
            "relation": {
                "isReviewOf": [
                    {"id-type": "doi", "id": "10.1234/example"}
                ]
            },
            "review": {
                "stage": "pre-publication",
                "type": "editor-report",
                "recommendation": "accept",
            },
        }
        self.session = Mock()
        self.session.get.side_effect = [
            FakeResponse(crossref_message(self.article)),
            FakeResponse(crossref_message({
                "items": [self.referee_report, self.editor_report]
            })),
        ]
        self.provider = CrossrefPeerReviewProvider(session=self.session)

    def test_accepts_matching_article_with_linked_prepublication_reviews(self):
        result = self.provider.verify_publication(self.paper)

        self.assertTrue(result["peer_reviewed"])
        self.assertEqual(result["matched_identifier"], "10.1234/example")
        self.assertEqual(result["publication_title"], self.paper["title"])
        self.assertEqual(
            result["publication_venue"], "Journal of Verified Science"
        )
        self.assertEqual(
            result["evidence_url"], "https://doi.org/10.1234/review.referee"
        )
        self.assertEqual(self.session.get.call_count, 2)

    def test_requires_doi(self):
        result = self.provider.verify_publication({"title": self.paper["title"]})
        self.assertFalse(result["peer_reviewed"])
        self.assertEqual(result["reason"], "crossref_requires_doi")
        self.session.get.assert_not_called()

    def test_accepts_trailing_sentence_punctuation_difference(self):
        self.paper["title"] = "A verified research paper."
        result = self.provider.verify_publication(self.paper)

        self.assertTrue(result["peer_reviewed"])
        self.assertEqual(
            result["publication_title"], "A verified research paper"
        )

    def test_accepts_straight_and_curly_quote_equivalence(self):
        self.paper["title"] = (
            "Conformational Restriction: An Effective Tactic in "
            "'Follow-On'-Based Drug Discovery"
        )
        self.article["title"] = [
            "Conformational Restriction: An Effective Tactic in "
            "‘Follow-On’-Based Drug Discovery"
        ]

        result = self.provider.verify_publication(self.paper)

        self.assertTrue(result["peer_reviewed"])
        self.assertEqual(self.session.get.call_count, 2)

    def test_preserves_meaningful_title_symbols(self):
        self.article["title"] = ["A verified research paper+"]
        result = self.provider.verify_publication(self.paper)

        self.assertFalse(result["peer_reviewed"])
        self.assertEqual(
            result["reason"], "crossref_article_metadata_mismatch"
        )
        self.assertEqual(self.session.get.call_count, 1)

    def test_rejects_article_metadata_mismatch(self):
        self.article["title"] = ["Different article"]
        result = self.provider.verify_publication(self.paper)
        self.assertFalse(result["peer_reviewed"])
        self.assertEqual(
            result["reason"], "crossref_article_metadata_mismatch"
        )
        self.assertEqual(self.session.get.call_count, 1)

    def test_accepts_referee_report_without_editor_report(self):
        self.session.get.side_effect = [
            FakeResponse(crossref_message(self.article)),
            FakeResponse(crossref_message({"items": [self.referee_report]})),
        ]

        result = self.provider.verify_publication(self.paper)

        self.assertTrue(result["peer_reviewed"])
        self.assertEqual(
            result["evidence_url"], "https://doi.org/10.1234/review.referee"
        )

    def test_review_without_explicit_referee_type_is_rejected(self):
        unclassified_review = {
            "DOI": "10.1234/review.unclassified",
            "relation": {
                "isReviewOf": [
                    {"id-type": "doi", "id": "10.1234/example"}
                ]
            },
            "review": {
                "stage": "pre-publication",
                "recommendation": "accept",
            },
        }
        self.session.get.side_effect = [
            FakeResponse(crossref_message(self.article)),
            FakeResponse(crossref_message({"items": [unclassified_review]})), FakeResponse(crossref_message({"items": [unclassified_review]})),
        ]

        result = self.provider.verify_publication(self.paper)

        self.assertFalse(result["peer_reviewed"])
        self.assertEqual(
            result["reason"],
            "crossref_prepublication_review_evidence_incomplete",
        )

    def test_referee_report_requires_its_own_doi(self):
        referee_without_doi = {
            "relation": self.referee_report["relation"],
            "review": self.referee_report["review"],
        }
        self.session.get.side_effect = [
            FakeResponse(crossref_message(self.article)),
            FakeResponse(crossref_message({"items": [referee_without_doi]})), FakeResponse(crossref_message({"items": [referee_without_doi]})),
        ]

        result = self.provider.verify_publication(self.paper)

        self.assertFalse(result["peer_reviewed"])
        self.assertEqual(
            result["reason"], "crossref_referee_record_missing_doi"
        )

    def test_skips_referee_record_without_doi_when_later_record_has_one(self):
        referee_without_doi = {
            "relation": self.referee_report["relation"],
            "review": self.referee_report["review"],
        }
        self.session.get.side_effect = [
            FakeResponse(crossref_message(self.article)),
            FakeResponse(crossref_message({
                "items": [referee_without_doi, self.referee_report]
            })),
        ]

        result = self.provider.verify_publication(self.paper)

        self.assertTrue(result["peer_reviewed"])
        self.assertEqual(
            result["evidence_url"], "https://doi.org/10.1234/review.referee"
        )

    def test_postpublication_reviews_do_not_qualify(self):
        self.referee_report["review"]["stage"] = "post-publication"
        self.editor_report["review"]["stage"] = "post-publication"
        self.session.get.side_effect = [
            FakeResponse(crossref_message(self.article)),
            FakeResponse(crossref_message({
                "items": [self.referee_report, self.editor_report]
            })), FakeResponse(crossref_message({
                "items": [self.referee_report, self.editor_report]
            })),
        ]
        result = self.provider.verify_publication(self.paper)
        self.assertFalse(result["peer_reviewed"])

    def test_unrelated_review_records_do_not_qualify(self):
        self.referee_report["relation"]["isReviewOf"][0]["id"] = "10.9999/other"
        self.editor_report["relation"]["isReviewOf"][0]["id"] = "10.9999/other"
        self.session.get.side_effect = [
            FakeResponse(crossref_message(self.article)),
            FakeResponse(crossref_message({
                "items": [self.referee_report, self.editor_report]
            })), FakeResponse(crossref_message({
                "items": [self.referee_report, self.editor_report]
            })),
        ]
        result = self.provider.verify_publication(self.paper)
        self.assertFalse(result["peer_reviewed"])

    def test_http_errors_propagate_to_fail_closed_verifier(self):
        response = Mock()
        response.raise_for_status.side_effect = TimeoutError("timeout")
        self.session.get.side_effect = None
        self.session.get.return_value = response
        with self.assertRaises(TimeoutError):
            self.provider.verify_publication(self.paper)

    def test_retries_temporary_timeout_and_then_succeeds(self):
        self.session.get.side_effect = [
            requests.exceptions.ReadTimeout("temporary timeout"),
            FakeResponse(crossref_message(self.article)),
            FakeResponse(crossref_message({
                "items": [self.referee_report, self.editor_report]
            })),
        ]

        with patch("src.agent.crossref_peer_review_provider.time.sleep"):
            result = self.provider.verify_publication(self.paper)

        self.assertTrue(result["peer_reviewed"])
        self.assertEqual(self.session.get.call_count, 3)

    def test_stops_after_three_temporary_timeouts(self):
        self.session.get.side_effect = requests.exceptions.ReadTimeout(
            "Crossref is unavailable"
        )

        with patch("src.agent.crossref_peer_review_provider.time.sleep"):
            with self.assertRaises(requests.exceptions.ReadTimeout):
                self.provider.verify_publication(self.paper)

        self.assertEqual(self.session.get.call_count, 3)

    def test_does_not_retry_permanent_http_error(self):
        response = Mock()
        response.status_code = 404
        error = requests.exceptions.HTTPError("not found", response=response)
        self.session.get.side_effect = None
        self.session.get.return_value = response
        response.raise_for_status.side_effect = error

        with patch("src.agent.crossref_peer_review_provider.time.sleep"):
            with self.assertRaises(requests.exceptions.HTTPError):
                self.provider.verify_publication(self.paper)

        self.assertEqual(self.session.get.call_count, 1)

    def test_timeout_is_bounded(self):
        with self.assertRaises(ValueError):
            CrossrefPeerReviewProvider(session=self.session, timeout=0)
        with self.assertRaises(ValueError):
            CrossrefPeerReviewProvider(session=self.session, timeout=31)


if __name__ == "__main__":
    unittest.main()
