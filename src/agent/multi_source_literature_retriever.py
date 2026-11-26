import re
import requests

from src.agent.literature_retriever import LiteratureRetriever
from src.agent.pubmed_retriever import PubMedRetriever


class MultiSourceLiteratureRetriever:
    """Search arXiv and PubMed using baseline and hybrid strategies."""

    STOP_WORDS = {
        "how", "what", "why", "when", "where", "who",
        "can", "could", "does", "do", "is", "are", "was",
        "were", "the", "a", "an", "to", "of", "in", "on",
        "for", "with", "while", "by", "and", "or", "as",
        "that", "this", "these", "those", "it", "its",
        "be", "been", "being", "we", "they", "their",
        "our", "from", "into", "whether", "based",
        "using", "use", "under",
    }

    def __init__(self, arxiv=None, pubmed=None):
        self.arxiv = arxiv or LiteratureRetriever()
        self.pubmed = pubmed or PubMedRetriever()

    @staticmethod
    def _normalize(paper, source):
        abstract = paper.get("abstract") or paper.get("summary") or ""
        paper_id = paper.get("id", "")

        url = paper.get("url", "")
        if not url and isinstance(paper_id, str) and paper_id.startswith("http"):
            url = paper_id
        elif not url and paper.get("pmid"):
            url = f"https://pubmed.ncbi.nlm.nih.gov/{paper['pmid']}/"

        return {
            **paper,
            "id": paper_id,
            "title": paper.get("title", ""),
            "abstract": abstract,
            "summary": abstract,
            "authors": paper.get("authors", []),
            "published": paper.get("published", ""),
            "url": url,
            "source": paper.get("source", source),
        }

    @classmethod
    def _context_terms(cls, query, limit=8):
        terms = [
            term for term in re.findall(r"[a-zA-Z0-9]+", query.lower())
            if term not in cls.STOP_WORDS and len(term) > 1
        ]
        return list(dict.fromkeys(terms))[:limit]

    @classmethod
    def _build_search_expressions(cls, query):
        """Build focused source-specific correction and evaluation expressions."""

        # Dynamic retrieval for general scientific research questions.
        query_lower = query.lower()

        ml_context = bool(re.search(
            r"\b(machine learning|neural networks?|predictive models?|regression models?|ml)\b",
            query_lower,
        ))

        prediction_context = bool(re.search(
            r"\b(predictions?|predictive|predictors?|forecasts?|forecasting)\b",
            query_lower,
        ))

        if not (ml_context and prediction_context):

            ignored = {
                "compare", "evaluate", "investigate", "analyze",
                "explain", "study", "research", "effect",
                "impact", "identify", "improve", "examine",
            }

            terms = [
                term for term in cls._context_terms(query)
                if term not in ignored
            ][:5]

            if not terms:
                terms = cls._context_terms(query)[:5]

            if not terms:
                return {
                    strategy: {"arXiv": None, "PubMed": None}
                    for strategy in (
                        "baseline",
                        "correction",
                        "independent_evaluation",
                    )
                }

            arxiv_topic = " AND ".join(
                f'all:"{term}"' for term in terms
            )

            pubmed_topic = " AND ".join(
                f'"{term}"[Title/Abstract]' for term in terms
            )

            return {
                "baseline": {
                    "arXiv": arxiv_topic,
                    "PubMed": pubmed_topic,
                },
                "correction": {
                    "arXiv": (
                        f'({arxiv_topic}) AND '
                        '(all:"method" OR all:"optimization" OR all:"experiment")'
                    ),
                    "PubMed": (
                        f'({pubmed_topic}) AND '
                        '("method"[Title/Abstract] OR '
                        '"optimization"[Title/Abstract] OR '
                        '"experiment"[Title/Abstract])'
                    ),
                },
                "independent_evaluation": {
                    "arXiv": (
                        f'({arxiv_topic}) AND '
                        '(all:"validation" OR all:"evaluation" OR all:"results")'
                    ),
                    "PubMed": (
                        f'({pubmed_topic}) AND '
                        '("validation"[Title/Abstract] OR '
                        '"evaluation"[Title/Abstract] OR '
                        '"results"[Title/Abstract])'
                    ),
                },
            }

        arxiv_model = (
            '(all:"machine learning" OR all:"neural network" '
            'OR all:"predictive model" OR all:"regression model")'
        )
        arxiv_prediction = (
            '(all:"prediction" OR all:"predictor" OR all:"forecast")'
        )
        arxiv_correction = (
            '(all:"prediction correction" '
            'OR all:"prediction error correction" '
            'OR all:"prediction-powered inference" '
            'OR (all:"recalibration" AND '
            '(all:"prediction model" OR all:"predictor" '
            'OR all:"forecast")) '
            'OR (all:"bias correction" AND '
            '(all:"prediction error" OR all:"predictor" '
            'OR all:"prediction model")) '
            'OR (all:"feedback loop" AND all:"prediction error") '
            'OR (all:"incremental update" AND all:"predictor") '
            'OR (all:"online update" AND all:"predictor"))'
        )

        pubmed_model = (
            '("machine learning"[Title/Abstract] '
            'OR "neural network"[Title/Abstract] '
            'OR "predictive model"[Title/Abstract] '
            'OR "regression model"[Title/Abstract])'
        )
        pubmed_prediction = (
            '("prediction"[Title/Abstract] '
            'OR "predictor"[Title/Abstract] '
            'OR "forecast"[Title/Abstract])'
        )
        arxiv_baseline = (
            f"{arxiv_model} AND {arxiv_prediction} AND "
            '(all:"prediction error" OR all:"forecast error" '
            'OR all:"prediction accuracy" OR all:"predictive performance" '
            'OR all:"model refinement" OR all:"model updating" '
            'OR all:"experimental validation" OR all:"generalization" '
            'OR all:"holdout")'
        )

        pubmed_baseline = (
            f"{pubmed_model} AND {pubmed_prediction} AND "
            '("prediction error"[Title/Abstract] '
            'OR "forecast error"[Title/Abstract] '
            'OR "prediction accuracy"[Title/Abstract] '
            'OR "predictive performance"[Title/Abstract] '
            'OR "model refinement"[Title/Abstract] '
            'OR "model updating"[Title/Abstract] '
            'OR "experimental validation"[Title/Abstract] '
            'OR "generalization"[Title/Abstract] '
            'OR "holdout"[Title/Abstract])'
        )

        pubmed_correction = (
            '("prediction correction"[Title/Abstract] '
            'OR "prediction error correction"[Title/Abstract] '
            'OR "prediction-powered inference"[Title/Abstract] '
            'OR ("recalibration"[Title/Abstract] AND '
            '("prediction model"[Title/Abstract] '
            'OR "predictor"[Title/Abstract] '
            'OR "forecast"[Title/Abstract])) '
            'OR ("bias correction"[Title/Abstract] AND '
            '("prediction error"[Title/Abstract] '
            'OR "predictor"[Title/Abstract] '
            'OR "prediction model"[Title/Abstract])) '
            'OR ("feedback loop"[Title/Abstract] AND '
            '"prediction error"[Title/Abstract]) '
            'OR ("incremental update"[Title/Abstract] AND '
            '"predictor"[Title/Abstract]) '
            'OR ("online update"[Title/Abstract] AND '
            '"predictor"[Title/Abstract]))'
        )

        correction_arxiv = (
            f"{arxiv_model} AND {arxiv_prediction} AND {arxiv_correction}"
        )
        evaluation_arxiv = (
            f"{arxiv_model} AND {arxiv_prediction} AND "
            '(all:"holdout" OR all:"external validation" '
            'OR all:"out-of-sample" OR all:"independent test" '
            'OR all:"external test" OR all:"generalization")'
        )

        correction_pubmed = (
            f"{pubmed_model} AND {pubmed_prediction} AND {pubmed_correction}"
        )
        evaluation_pubmed = (
            f"{pubmed_model} AND {pubmed_prediction} AND "
            '("holdout"[Title/Abstract] '
            'OR "external validation"[Title/Abstract] '
            'OR "out-of-sample"[Title/Abstract] '
            'OR "independent test"[Title/Abstract] '
            'OR "external test"[Title/Abstract] '
            'OR "generalization"[Title/Abstract])'
        )

        return {
            "baseline": {
                "arXiv": arxiv_baseline,
                "PubMed": pubmed_baseline,
            },
            "correction": {
                "arXiv": correction_arxiv,
                "PubMed": correction_pubmed,
            },
            "independent_evaluation": {
                "arXiv": evaluation_arxiv,
                "PubMed": evaluation_pubmed,
            },
        }

    @staticmethod
    def _doi_key(paper):
        doi = paper.get("doi")
        if not isinstance(doi, str) or not doi.strip():
            return ""
        doi = doi.strip().lower()
        doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi)
        return doi.rstrip(" .")

    @staticmethod
    def _title_key(paper):
        title = paper.get("title", "")
        if not isinstance(title, str):
            return ""
        return " ".join(re.findall(r"[a-z0-9]+", title.lower()))

    @classmethod
    def _same_paper(cls, first, second):
        first_doi = cls._doi_key(first)
        second_doi = cls._doi_key(second)

        if first_doi and second_doi:
            return first_doi == second_doi

        first_title = cls._title_key(first)
        second_title = cls._title_key(second)
        return bool(first_title and second_title and first_title == second_title)

    @classmethod
    def _merge_paper(cls, existing, incoming):
        """Merge metadata without overwriting useful existing values."""
        for key, value in incoming.items():
            if key in ("retrieval_strategies", "sources"):
                continue
            if value and not existing.get(key):
                existing[key] = value

        strategies = existing.setdefault("retrieval_strategies", [])
        for strategy in incoming.get("retrieval_strategies", []):
            if strategy not in strategies:
                strategies.append(strategy)

        sources = existing.setdefault("sources", [])
        incoming_source = incoming.get("source")
        if incoming_source and incoming_source not in sources:
            sources.append(incoming_source)

    def search(self, query, max_results=5):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must be a non-empty string.")

        if (
            not isinstance(max_results, int)
            or isinstance(max_results, bool)
            or max_results < 1
        ):
            raise ValueError("max_results must be a positive integer.")

        # Focused baseline discovery is supplemented by hybrid branches.
        expressions = self._build_search_expressions(query)

        searches = [
            (
                "baseline",
                "arXiv",
                self.arxiv,
                expressions["baseline"]["arXiv"],
            ),
            (
                "baseline",
                "PubMed",
                self.pubmed,
                expressions["baseline"]["PubMed"],
            ),
        ]

        for strategy, source_expressions in expressions.items():
            if strategy == "baseline":
                continue

            searches.extend([
                (strategy, "arXiv", self.arxiv, source_expressions["arXiv"]),
                (strategy, "PubMed", self.pubmed, source_expressions["PubMed"]),
            ])

        papers = []
        errors = []
        successful_calls = 0

        for strategy, source_name, retriever, expression in searches:
            try:
                if expression is None:
                    source_papers = retriever.search(
                        query, max_results=max_results
                    )
                else:
                    source_papers = retriever.search(
                        query,
                        max_results=max_results,
                        search_expression=expression,
                    )
                successful_calls += 1
            except (requests.RequestException, ValueError) as exc:
                errors.append(f"{source_name}/{strategy}: {exc}")
                continue

            for paper in source_papers:
                normalized = self._normalize(paper, source_name)
                normalized["retrieval_strategies"] = [strategy]
                normalized["sources"] = [normalized["source"]]

                duplicate = next(
                    (
                        existing for existing in papers
                        if self._same_paper(existing, normalized)
                    ),
                    None,
                )

                if duplicate is None:
                    papers.append(normalized)
                else:
                    self._merge_paper(duplicate, normalized)

        if successful_calls == 0 and errors:
            raise RuntimeError(
                "All literature sources failed. " + " | ".join(errors)
            )

        # Select across strategies before applying the final result limit.
        # This prevents baseline DOI-rich results from crowding out every
        # correction and independent-evaluation result.
        strategy_priority = (
            "correction",
            "independent_evaluation",
            "baseline",
        )

        strategy_papers = {}
        for strategy in strategy_priority:
            candidates = [
                paper for paper in papers
                if strategy in paper.get("retrieval_strategies", [])
            ]
            candidates.sort(
                key=lambda paper: bool(self._doi_key(paper)),
                reverse=True,
            )
            strategy_papers[strategy] = candidates

        selected = []
        selected_ids = set()
        max_rounds = max(
            (len(items) for items in strategy_papers.values()),
            default=0,
        )

        # Round-robin selection gives each available strategy an opportunity.
        for index in range(max_rounds):
            for strategy in strategy_priority:
                candidates = strategy_papers[strategy]
                if index >= len(candidates):
                    continue

                paper = candidates[index]
                paper_identity = id(paper)

                if paper_identity not in selected_ids:
                    selected.append(paper)
                    selected_ids.add(paper_identity)

        # Preserve any records that do not carry a recognized strategy label.
        remaining = [
            paper for paper in papers if id(paper) not in selected_ids
        ]
        remaining.sort(
            key=lambda paper: bool(self._doi_key(paper)),
            reverse=True,
        )
        selected.extend(remaining)

        # DOI prioritization is not a peer-review verification.
        return selected[:max_results]
