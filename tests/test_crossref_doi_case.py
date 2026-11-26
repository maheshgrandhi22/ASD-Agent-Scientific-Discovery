
from unittest.mock import patch

from src.agent.crossref_peer_review_provider import CrossrefPeerReviewProvider


def test_lowercase_doi_recovers_uppercase_review_relationship():

    provider = CrossrefPeerReviewProvider()

    article = {
        "DOI": "10.1234/example",
        "type": "journal-article",
        "title": ["Scientific prediction study"],
        "container-title": ["Scientific Journal"],
    }

    review = {
        "DOI": "10.1234/example/review1",
        "review": {
            "stage": "pre-publication",
            "type": "referee-report",
        },
        "relation": {
            "is-review-of": [
                {
                    "id-type": "doi",
                    "id": "10.1234/EXAMPLE",
                }
            ]
        },
    }

    with patch.object(
        provider,
        "_get_json",
        side_effect=[
            article,
            {"items": []},
            {"items": [review]},
        ],
    ) as mock_request:

        result = provider.verify_publication({
            "doi": "10.1234/example",
            "title": "Scientific prediction study",
        })

    assert result["peer_reviewed"] is True
    assert result["evidence_url"] == (
        "https://doi.org/10.1234/example/review1"
    )

    assert mock_request.call_count == 3

    assert mock_request.call_args_list[1].kwargs["params"]["filter"] == (
        "type:peer-review,relation.object:10.1234/example"
    )

    assert mock_request.call_args_list[2].kwargs["params"]["filter"] == (
        "type:peer-review,relation.object:10.1234/EXAMPLE"
    )
