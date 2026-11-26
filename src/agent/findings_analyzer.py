import re
from collections import Counter


class FindingsAnalyzer:
    """Rank scientific papers and summarize their findings."""

    STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "can",
        "could", "do", "does", "for", "from", "how", "in", "is",
        "it", "of", "on", "or", "the", "this", "to", "was",
        "were", "what", "which", "why", "with", "using", "use",
        "improve", "based", "new", "study", "paper", "research",
        "model", "models", "method", "methods", "approach",
    }

    def _keywords(self, text):
        return {
            word
            for word in re.findall(r"[a-zA-Z0-9]+", text.lower())
            if word not in self.STOPWORDS
        }

    def _extract_findings(self, abstract, keywords):
        # Keep verbatim sentences. Rank methods, outcomes and caveats ahead
        # of introductory motivation, without inventing measurements.
        sentences = list(dict.fromkeys(s.strip() for s in
            re.split(r"(?<=[.!?])\s+", abstract.strip()) if s.strip()))
        if not sentences:
            return []
        methods = re.compile(r"\b(train(?:ed|ing)?|classifi\w*|regression|ensemble|"
            r"descriptor\w*|fingerprint\w*|dataset\w*|cross.validation|"
            r"random forest|validation|feature selection|assay\w*|"
            r"experiment\w*|compar\w*|optim\w*|benchmark\w*)\b", re.I)
        results = re.compile(r"\b(auroc|auc|accuracy|precision|recall|rmse|mae|"
            r"outperform\w*|achiev\w*|significan\w*|confidence interval|"
            r"sensitivity|specificity|result\w*|f1)\b", re.I)
        limitations = re.compile(r"\b(limitations?|uncertain\w*|bias|confound\w*|"
            r"not generaliz\w*|external validation|independent validation)\b", re.I)
        def rank(s):
            overlap = len(self._keywords(s) & keywords)
            return (2 * overlap + 2 * min(3, len(set(methods.findall(s.lower()))))
                    + 3 * min(3, len(set(results.findall(s.lower()))))
                    + 2 * bool(limitations.search(s))
                    + 2 * bool(re.search(r"\d+(?:\.\d+)?\s*%", s)))
        relevant = [s for s in sentences if self._keywords(s) & keywords]
        if not relevant:
            return sentences[:1]
        # Once relevance to the question is established, technical sentences
        # may refer to the same study without repeating the query keywords.
        pool = [s for s in sentences if s in relevant or methods.search(s)
                or results.search(s) or limitations.search(s)]
        ranked = sorted(pool, key=rank, reverse=True)
        chosen = []
        for pattern in (results, methods, limitations):
            match = next((s for s in ranked if s not in chosen and pattern.search(s)), None)
            if match is not None:
                chosen.append(match)
        chosen.extend(s for s in ranked if s not in chosen)
        return chosen[:3]

    def analyze(self, research_question, papers):
        """Score papers and extract findings relevant to the question."""
        if not isinstance(research_question, str) or not research_question.strip():
            raise ValueError("Research question cannot be empty.")

        if not isinstance(papers, list):
            raise ValueError("Papers must be provided as a list.")

        keywords = self._keywords(research_question)

        if not keywords:
            raise ValueError("Research question must contain useful keywords.")

        analyzed_papers = []

        for paper in papers:
            if not isinstance(paper, dict):
                raise ValueError("Each paper must be a dictionary.")

            title = paper.get("title", "")
            abstract = paper.get("abstract", "")

            if not isinstance(title, str) or not isinstance(abstract, str):
                raise ValueError("Paper title and abstract must be text.")

            title_keywords = self._keywords(title)
            abstract_keywords = self._keywords(abstract)

            matched_title = keywords.intersection(title_keywords)
            matched_abstract = keywords.intersection(abstract_keywords)

            score = round(
                100 * (
                    2 * len(matched_title) + len(matched_abstract)
                ) / (3 * len(keywords))
            )

            result = dict(paper)
            result["relevance_score"] = min(score, 100)
            result["key_findings"] = self._extract_findings(
                abstract, keywords
            )
            analyzed_papers.append(result)

        analyzed_papers.sort(
            key=lambda paper: paper["relevance_score"],
            reverse=True,
        )

        return analyzed_papers

    def create_research_summary(self, research_question, analyzed_papers):
        """Summarize findings and identify themes across analyzed papers."""
        if not isinstance(research_question, str) or not research_question.strip():
            raise ValueError("Research question cannot be empty.")

        if not isinstance(analyzed_papers, list):
            raise ValueError("Analyzed papers must be provided as a list.")

        if not analyzed_papers:
            return {
                "research_question": research_question.strip(),
                "paper_count": 0,
                "summary": "No papers were available for analysis.",
                "common_themes": [],
            }

        theme_counts = Counter()
        summary_findings = []
        per_paper = []

        for paper in analyzed_papers:
            if not isinstance(paper, dict):
                raise ValueError("Each paper must be a dictionary.")

            title = paper.get("title", "")
            abstract = paper.get("abstract", "")
            findings = paper.get("key_findings", [])

            if not isinstance(title, str) or not isinstance(abstract, str):
                raise ValueError("Paper title and abstract must be text.")

            if not isinstance(findings, list) or not all(
                isinstance(item, str) for item in findings
            ):
                raise ValueError("Key findings must be a list of text.")

            paper_keywords = self._keywords(title + " " + abstract)

            # Count each theme at most once per paper.
            theme_counts.update(paper_keywords)

            per_paper.append([f for f in findings if f.strip()])

        # Round-robin coverage: avoid spending the entire summary on one paper.
        for i in range(max((len(f) for f in per_paper), default=0)):
            for findings in per_paper:
                if i < len(findings) and findings[i] not in summary_findings:
                    summary_findings.append(findings[i])

        common_themes = [
            {"theme": word, "paper_count": count}
            for word, count in theme_counts.most_common()
            if count >= 2
        ][:5]

        if summary_findings:
            summary = " ".join(summary_findings[:5])
        else:
            summary = (
                "Papers were analyzed, but no key findings were extracted."
            )

        return {
            "research_question": research_question.strip(),
            "paper_count": len(analyzed_papers),
            "summary": summary,
            "common_themes": common_themes,
        }
