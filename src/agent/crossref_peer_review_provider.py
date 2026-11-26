"""Positive-only peer-review verification using Crossref's registered reports.

A work is accepted only when Crossref returns matching journal-article
metadata and a linked, explicitly classified pre-publication referee report
with its own DOI. Missing or incomplete Crossref metadata is treated as
unverified, never as proof of rejection or fraud.
"""

import re
import time
from urllib.parse import quote

import requests


class CrossrefPeerReviewProvider:
    """Verify DOI publications using Crossref-registered peer-review records."""

    BASE_URL = "https://api.crossref.org"
    PROVIDER_NAME = "Crossref registered pre-publication peer-review records"

    def __init__(self, session=None, timeout=10, mailto=None, max_attempts=3):
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or timeout <= 0
            or timeout > 30
        ):
            raise ValueError("timeout must be a number between 0 and 30 seconds.")
        if (
            not isinstance(max_attempts, int)
            or isinstance(max_attempts, bool)
            or max_attempts < 1
            or max_attempts > 3
        ):
            raise ValueError("max_attempts must be an integer between 1 and 3.")

        self.session = session or requests.Session()
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.mailto = mailto.strip() if isinstance(mailto, str) else ""

    @staticmethod
    def _normalise(value):
        if not isinstance(value, str):
            return ""

        value = value.casefold().strip()
        value = value.translate(str.maketrans({
            "\u2018": "'",
            "\u2019": "'",
            "\u201b": "'",
            "\u201c": '"',
            "\u201d": '"',
        }))

        # Preserve meaningful title symbols.
        value = re.sub(r"[.!?]+$", "", value)
        return " ".join(value.split())
    @staticmethod
    def _normalise_doi(value):
        if not isinstance(value, str):
            return ""
        value = value.strip().casefold()
        value = re.sub(r"^https?://(dx\.)?doi\.org/", "", value)
        value = re.sub(r"^doi:\s*", "", value)
        return value.strip()

    @staticmethod
    def _relation_targets_doi(record, doi):
        relation = record.get("relation")
        if not isinstance(relation, dict):
            return False

        for relation_type, targets in relation.items():
            normalised_type = "".join(
                character for character in str(relation_type).casefold()
                if character.isalnum()
            )
            if normalised_type != "isreviewof":
                continue
            if not isinstance(targets, list):
                continue
            for target in targets:
                if not isinstance(target, dict):
                    continue
                target_id = CrossrefPeerReviewProvider._normalise_doi(
                    target.get("id", "")
                )
                target_type = str(target.get("id-type", "")).strip().casefold()
                if target_type == "doi" and target_id == doi.casefold():
                    return True
        return False

    def _get_json(self, url, params=None):
        request_params = dict(params or {})
        if self.mailto:
            request_params["mailto"] = self.mailto

        for attempt in range(self.max_attempts):
            try:
                response = self.session.get(
                    url,
                    params=request_params or None,
                    timeout=self.timeout,
                    headers={
                        "User-Agent": "Grand-ASD-Agent/1.0 (publication verification)"
                    },
                )
                response.raise_for_status()

            except requests.exceptions.HTTPError as exc:
                status_code = (
                    exc.response.status_code
                    if exc.response is not None
                    else None
                )
                retryable = status_code in {429, 500, 502, 503, 504}

                if not retryable or attempt == self.max_attempts - 1:
                    raise

                time.sleep(0.25 * (2 ** attempt))

            except (
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
            ):
                if attempt == self.max_attempts - 1:
                    raise

                time.sleep(0.25 * (2 ** attempt))

            else:
                break

        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("message"), dict):
            raise ValueError("Crossref returned an invalid metadata response.")
        return payload["message"]

    def verify_publication(self, paper):
        """Return the provider contract expected by PublicationVerifier."""
        doi = paper.get("doi") if isinstance(paper, dict) else None
        if not isinstance(doi, str) or not doi.strip():
            return {
                "peer_reviewed": False,
                "reason": "crossref_requires_doi",
            }
        doi = self._normalise_doi(doi)
        if not doi:
            return {
                "peer_reviewed": False,
                "reason": "crossref_requires_doi",
            }

        article_url = f"{self.BASE_URL}/works/{quote(doi, safe='')}"
        article = self._get_json(article_url)

        returned_doi = str(article.get("DOI", "")).strip().casefold()
        article_title = next(
            (item.strip() for item in article.get("title", [])
             if isinstance(item, str) and item.strip()),
            "",
        ) if isinstance(article.get("title"), list) else ""
        venue_values = article.get("container-title", [])
        venue = next(
            (item.strip() for item in venue_values
             if isinstance(item, str) and item.strip()),
            "",
        ) if isinstance(venue_values, list) else ""

        if (
            returned_doi != doi.casefold()
            or article.get("type") != "journal-article"
            or self._normalise(article_title) != self._normalise(paper.get("title"))
            or not venue
        ):
            return {
                "peer_reviewed": False,
                "reason": "crossref_article_metadata_mismatch",
            }

        canonical_doi = str(article.get("DOI", "")).strip()

        original_doi = str(paper.get("doi", "")).strip()
        original_doi = re.sub(
            r"^https?://(dx\.)?doi\.org/",
            "",
            original_doi,
            flags=re.IGNORECASE,
        )
        original_doi = re.sub(
            r"^doi:\s*",
            "",
            original_doi,
            flags=re.IGNORECASE,
        ).strip()

        doi_variants = list(dict.fromkeys(
            value for value in (
                original_doi,
                canonical_doi,
                doi,
                doi.upper(),
            )
            if value and value.casefold() == doi.casefold()
        ))

        items = []

        for identifier in doi_variants:
            reviews_message = self._get_json(
                f"{self.BASE_URL}/works",
                params={
                    "filter": f"type:peer-review,relation.object:{identifier}",
                    "rows": 100,
                },
            )

            records = reviews_message.get("items", [])

            if not isinstance(records, list):
                items = records
                break

            items.extend(records)

            if any(
                isinstance(record, dict)
                and self._relation_targets_doi(record, doi)
                and isinstance(record.get("review"), dict)
                and record["review"].get("stage") == "pre-publication"
                and record["review"].get("type") == "referee-report"
                and isinstance(record.get("DOI"), str)
                and record["DOI"].strip()
                for record in items
            ):
                break
        if not isinstance(items, list):
            return {
                "peer_reviewed": False,
                "reason": "crossref_invalid_review_records",
            }

        referee_records = []
        for record in items:
            if not isinstance(record, dict):
                continue
            if not self._relation_targets_doi(record, doi):
                continue
            review = record.get("review")
            if not isinstance(review, dict):
                continue
            if review.get("stage") != "pre-publication":
                continue
            if review.get("type") == "referee-report":
                referee_records.append(record)

        if not referee_records:
            return {
                "peer_reviewed": False,
                "reason": "crossref_prepublication_review_evidence_incomplete",
            }

        referee_doi = next(
            (
                record["DOI"].strip()
                for record in referee_records
                if isinstance(record.get("DOI"), str)
                and record["DOI"].strip()
            ),
            "",
        )
        if not referee_doi:
            return {
                "peer_reviewed": False,
                "reason": "crossref_referee_record_missing_doi",
            }

        return {
            "peer_reviewed": True,
            "matched_identifier": doi,
            "publication_title": article_title,
            "publication_venue": venue,
            "evidence_url": f"https://doi.org/{quote(referee_doi, safe='/')}",
        }
