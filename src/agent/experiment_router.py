
from pathlib import Path

from src.agent.publication_verifier import PublicationVerifier
from src.agent.docker_sandbox import DockerSandbox


class ScientificExperimentRouter:
    """Select supported experiments using verified literature."""

    TOXICITY_DOI = "10.1039/d3ra07322j"

    def run(
        self,
        question,
        hypotheses,
        evidence,
        sandbox,
        enabled=False
    ):

        if not enabled:
            return {"status": "disabled"}

        topic = question.lower()

        if "toxic" not in topic or not any(
            word in topic for word in (
                "molecul", "chemical", "compound", "drug"
            )
        ):
            from src.agent.benchmark_experiments import route_benchmark
            return route_benchmark(question, hypotheses, evidence, sandbox)

        supporting_papers = [
            paper for paper in evidence
            if PublicationVerifier.is_verified_record(paper)
            and str(paper.get("doi", "")).lower()
            == self.TOXICITY_DOI
        ]

        if not supporting_papers:
            return {
                "status": "skipped_insufficient_evidence"
            }

        supporting_ids = {
            str(paper.get("paper_id", "")).lower()
            for paper in supporting_papers
            if paper.get("paper_id")
        }

        candidates = [
            item for item in hypotheses
            if (
                str(item.get("supporting_paper_id", "")).lower()
                in supporting_ids
                or self.TOXICITY_DOI in str(
                    item.get("source_url", "")
                ).lower()
            )
            and "toxic" in str(
                item.get("hypothesis", "")
            ).lower()
            and any(
                word in str(item.get("hypothesis", "")).lower()
                for word in (
                    "predict", "machine learning", "computational"
                )
            )
        ]

        if not candidates:
            return {
                "status": "skipped_no_matching_hypothesis"
            }

        if not isinstance(sandbox, DockerSandbox):
            return {
                "status": "blocked",
                "reason": "Docker sandbox required."
            }

        if not Path("data/tox21.csv.gz").exists():
            return {
                "status": "dataset_unavailable"
            }

        try:
            from scripts.train_toxicity_model import (
                run_toxicity_experiment
            )

            report = run_toxicity_experiment(
                sandbox=sandbox,
                output_path=(
                    "data/toxicity_auto_experiment_results.json"
                )
            )

            return {
                "status": "completed",
                "selected_experiment": "Tox21 SR-p53 classification",
                "selection_method": "verified_evidence_rule",
                "literature_hypothesis": candidates[0]["hypothesis"],
                "tested_hypothesis": report["hypothesis"],
                "scope": "Narrow literature-informed assay experiment",
                "results": report
            }

        except Exception as error:
            return {
                "status": "failed",
                "error": str(error)
            }
