import re
import requests
import xml.etree.ElementTree as ET


class LiteratureRetriever:
    API_URL = "https://export.arxiv.org/api/query"
    REQUEST_TIMEOUT = 20

    def search(self, query, max_results=5, *, search_expression=None, recent=False):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must be a non-empty string.")

        if not isinstance(max_results, int) or isinstance(max_results, bool) or max_results < 1:
            raise ValueError("max_results must be a positive integer.")

        if search_expression is not None:
            if not isinstance(search_expression, str) or not search_expression.strip():
                raise ValueError("search_expression must be a non-empty string.")
            expression = search_expression.strip()
        else:
            stop_words = {
                "how", "what", "why", "when", "where", "who",
                "can", "could", "does", "do", "is", "are", "was",
                "were", "the", "a", "an", "to", "of", "in", "on",
                "for", "with", "while", "by", "and", "or", "as",
                "that", "this", "these", "those", "it", "its",
                "be", "been", "being", "we", "they", "their",
                "our", "from", "into", "whether", "based",
                "using", "use", "under",
            }
            search_terms = [
                word for word in re.findall(r"[a-zA-Z0-9]+", query.lower())
                if word not in stop_words and len(word) > 1
            ]
            search_terms = list(dict.fromkeys(search_terms))[:15]

            if not search_terms:
                raise ValueError("Search query contains no usable keywords.")

            expression = " OR ".join(
                f'all:"{word}"' for word in search_terms
            )

        try:
            response = requests.get(
                self.API_URL,
                params={
                    "search_query": expression,
                    "start": 0,
                    "max_results": max_results,
                    "sortBy": "submittedDate" if recent else "relevance",
                },
                timeout=self.REQUEST_TIMEOUT,
            )
        except requests.Timeout as exc:
            raise requests.Timeout(
                f"arXiv request timed out after "
                f"{self.REQUEST_TIMEOUT} seconds."
            ) from exc
        except requests.ConnectionError as exc:
            raise requests.ConnectionError(
                "Unable to connect to the arXiv API."
            ) from exc

        response.raise_for_status()

        try:
            root = ET.fromstring(response.content)
        except ET.ParseError as exc:
            raise ValueError(
                "Invalid XML response received from arXiv."
            ) from exc

        namespace = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }

        papers = []
        seen_ids = set()

        for entry in root.findall("atom:entry", namespace):
            paper_id = entry.findtext("atom:id", default="", namespaces=namespace)

            if not paper_id or paper_id in seen_ids:
                continue

            seen_ids.add(paper_id)

            title = entry.findtext(
                "atom:title", default="", namespaces=namespace
            ).strip()

            summary = entry.findtext(
                "atom:summary", default="", namespaces=namespace
            ).strip()

            authors = [
                author.findtext(
                    "atom:name", default="", namespaces=namespace
                ).strip()
                for author in entry.findall("atom:author", namespace)
            ]

            published = entry.findtext(
                "atom:published", default="", namespaces=namespace
            )
            doi = entry.findtext(
                "arxiv:doi", default="", namespaces=namespace
            ).strip()
            journal_ref = entry.findtext(
                "arxiv:journal_ref", default="", namespaces=namespace
            ).strip()

            papers.append(
                {
                    "id": paper_id,
                    "title": title,
                    "summary": summary,
                    "authors": authors,
                    "published": published,
                    "doi": doi,
                    "journal_ref": journal_ref,
                }
            )

        return papers
