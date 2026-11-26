
import re
import html
import requests
from urllib.parse import quote


class ReviewFirstRetriever:

    def __init__(self, base_retriever, provider):
        self.base = base_retriever
        self.provider = provider

    @staticmethod
    def clean(value):
        return " ".join(
            html.unescape(
                re.sub(r"<[^>]+>", " ", value or "")
            ).split()
        )

    def verified(self, paper):
        try:
            result = self.provider.verify_publication(paper)
            return result.get("peer_reviewed") is True
        except (requests.RequestException, ValueError):
            return False

    def load_article(self, doi):

        article = self.provider._get_json(
            "https://api.crossref.org/works/" +
            quote(doi, safe="")
        )

        if article.get("type") != "journal-article":
            return None

        titles = article.get("title", [])

        if not titles:
            return None

        abstract = self.clean(article.get("abstract"))

        # Attempt to retrieve a more complete abstract.
        if len(abstract) < 400:
            try:
                response = requests.get(
                    "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                    params={
                        "query": f'DOI:"{doi}"',
                        "format": "json",
                        "resultType": "core"
                    },
                    timeout=20
                )
                response.raise_for_status()

                for item in response.json().get(
                    "resultList", {}
                ).get("result", []):

                    if str(item.get("doi", "")).casefold() != doi.casefold():
                        continue

                    candidate = self.clean(item.get("abstractText"))

                    if len(candidate) > len(abstract):
                        abstract = candidate

            except (requests.RequestException, ValueError):
                pass

        if not abstract:
            return None

        url = "https://doi.org/" + doi

        return {
            "id": url,
            "doi": doi,
            "title": titles[0],
            "abstract": abstract,
            "summary": abstract,
            "abstract_quality": (
                "short_description" if len(abstract) < 400
                else "extended_abstract_text"
            ),
            "authors": [
                (a.get("given", "") + " " +
                 a.get("family", "")).strip()
                for a in article.get("author", [])
            ],
            "published": "-".join(map(
                str,
                article.get("published", {})
                .get("date-parts", [[]])[0]
            )),
            "url": url,
            "source": "Crossref",
            "retrieval_strategies": ["review_first"]
        }

    def review_search(self, query, max_results):

        ignored = {
            "what", "is", "are", "how", "can", "the",
            "of", "a", "an", "in", "does", "and",
            "explain", "describe", "investigate"
        }

        terms = [
            word for word in re.findall(
                r"[a-zA-Z0-9]+", query.lower()
            )
            if word not in ignored and len(word) > 1
        ][:8]

        if not terms:
            return []

        topic = " ".join(terms)

        normalized = re.sub(
            r"\bmolecules?\b", "molecular", topic
        )

        queries = list(dict.fromkeys([normalized, topic]))

        verified = []
        checked = set()

        for expression in queries:

            try:
                response = self.provider._get_json(
                    "https://api.crossref.org/works",
                    params={
                        "filter": "type:peer-review",
                        "query.bibliographic": expression,
                        "rows": 50
                    }
                )
            except (requests.RequestException, ValueError):
                continue

            for review in response.get("items", []):

                metadata = review.get("review") or {}

                if metadata.get("stage") != "pre-publication":
                    continue

                if metadata.get("type") != "referee-report":
                    continue

                targets = review.get(
                    "relation", {}
                ).get("is-review-of", [])

                for target in targets:

                    doi = target.get("id", "")

                    if target.get("id-type") != "doi":
                        continue

                    if not doi or doi.casefold() in checked:
                        continue

                    checked.add(doi.casefold())

                    try:
                        paper = self.load_article(doi)

                        if not paper:
                            continue

                        title = paper["title"].lower()

                        matches = sum(
                            term[:5] in title
                            for term in terms
                        )

                        required = max(
                            1, (2 * len(terms) + 2) // 3
                        )

                        if matches < required:
                            continue

                        if self.verified(paper):
                            verified.append(paper)
                            print(
                                "Review-first verified:",
                                paper["title"]
                            )

                    except (requests.RequestException, ValueError):
                        continue

                    if len(verified) >= max_results:
                        return verified

                    if len(checked) >= 15:
                        return verified

        return verified

    def search(self, query, max_results=5):

        try:
            ordinary = self.base.search(
                query, max_results=max_results
            )
        except (requests.RequestException, RuntimeError):
            ordinary = []

        if any(self.verified(paper) for paper in ordinary):
            return ordinary

        print("Searching registered peer-review reports...")

        fallback = self.review_search(query, max_results)

        if fallback:
            return fallback[:max_results]

        return ordinary
