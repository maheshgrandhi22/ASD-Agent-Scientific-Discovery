
import requests
from src.agent.research_reliability import unique_publications, workflow_outcome
import time
from pathlib import Path

from input_validator import validate_research_question
from src.agent.research_planner import ResearchPlanner
from src.agent.literature_retriever import LiteratureRetriever
from src.agent.findings_analyzer import FindingsAnalyzer
from src.agent.result_exporter import ResultExporter
from src.agent.multi_source_literature_retriever import (
    MultiSourceLiteratureRetriever,
)
from src.agent.agent_roles import (
    LiteratureReviewer,
    HypothesisGenerator,
    CodeExecutor,
)
from src.agent.vector_store import ScientificVectorStore
from src.agent.experiment_feedback_loop import ExperimentFeedbackLoop
from src.agent.experiment_builder import ScientificExperimentBuilder
from src.agent.statistical_critic import StatisticalCritic
from src.agent.holdout_evaluator import HoldoutEvaluator
from src.agent.docker_sandbox import DockerSandbox
from src.agent.multimodal_ingestion import MultimodalPDFIngestor
from src.agent.publication_verifier import PublicationVerifier
from src.agent.crossref_peer_review_provider import CrossrefPeerReviewProvider


class ScientificDiscoveryAgent:
    """Coordinate the scientific discovery workflow."""

    def __init__(
        self, vector_store=None, sandbox=None, code_reviser=None,
        experiment_builder=None, pdf_ingestor=None,
        gemini_client=None, statistical_critic=None,
        publication_verifier=None, holdout_evaluator=None,
    ):
        self.name = "Autonomous Scientific Discovery Agent"
        self.planner = ResearchPlanner()

        self.literature_retriever = LiteratureRetriever()
        self.multi_source_retriever = MultiSourceLiteratureRetriever(
            arxiv=self.literature_retriever
        )

        self.findings_analyzer = FindingsAnalyzer()
        self.literature_reviewer = LiteratureReviewer(
            retriever=self.multi_source_retriever,
            analyzer=self.findings_analyzer,
        )
        self.hypothesis_generator = HypothesisGenerator(gemini_client=gemini_client)
        self.experiment_builder = (
            experiment_builder or ScientificExperimentBuilder()
        )
        self.code_executor = CodeExecutor(sandbox=sandbox)
        self.feedback_loop = (
            ExperimentFeedbackLoop(
                executor=self.code_executor,
                reviser=code_reviser,
            )
            if code_reviser is not None
            else None
        )
        self.result_exporter = ResultExporter()
        self.statistical_critic = (
            statistical_critic
            if statistical_critic is not None
            else StatisticalCritic()
        )
        self.holdout_evaluator = (
            holdout_evaluator
            if holdout_evaluator is not None
            else HoldoutEvaluator()
        )

        # Allow injection of a persistent store for testing or reuse.
        self.vector_store = vector_store
        self.pdf_ingestor = pdf_ingestor or MultimodalPDFIngestor(gemini_client=gemini_client)
        self.publication_verifier = (
            publication_verifier
            if publication_verifier is not None
            else PublicationVerifier(
                provider=CrossrefPeerReviewProvider(),
                provider_name=CrossrefPeerReviewProvider.PROVIDER_NAME,
            )
        )
        if not callable(getattr(self.publication_verifier, 'verify', None)):
            raise ValueError(
                'publication_verifier must implement verify(paper).'
            )

    @staticmethod
    def _build_execution_metrics(started_at):
        """Return measured duration and explicit unavailable cost metadata."""
        return {
            "workflow_duration_seconds": round(time.perf_counter() - started_at, 6),
            "duration_unit": "seconds",
            "token_usage_status": "not_exposed_by_provider",
            "api_cost_status": "not_available",
        }

    def run(self, research_question, pdf_paths=None, dataset=None, *, recovery=None):
        """Run the scientific discovery workflow."""
        workflow_started_at = time.perf_counter()
        valid, message = validate_research_question(research_question)

        if not valid:
            print(f"Invalid research question: {message}")
            return False

        if recovery is not None and pdf_paths:
            raise ValueError("Checkpoint recovery does not support temporary PDF uploads.")

        holdout_evaluation = self.holdout_evaluator.evaluate(
            dataset if dataset is not None else []
        )

        # Analyze paired data independently of literature retrieval and execution.
        # This analysis does not establish scientific validity.
        if dataset is None:
            statistical_critic_result = {
                "critic": "StatisticalCritic",
                "method": "paired_t_test_on_absolute_prediction_error",
                "status": "not_provided",
                "sample_size": 0,
                "p_value": None,
                "confidence_interval": None,
                "reason": "No paired evaluation dataset was supplied.",
            }
        else:
            statistical_critic_result = self.statistical_critic.evaluate(dataset)

        statistical_critic_result["evaluation_scope"] = "independent_paired_dataset"
        statistical_critic_result["scientific_validation"] = "not_established"
        statistical_critic_result["notice"] = (
            "This is an independent analysis of the uploaded paired dataset. "
            "It does not validate literature evidence, a generated hypothesis, "
            "or execution of an agent-generated experiment."
        )

        # Extract optional PDF material while preserving source page references.
        pdf_documents = []

        if pdf_paths is not None:
            if isinstance(pdf_paths, (str, Path)):
                pdf_paths = [pdf_paths]

            if not isinstance(pdf_paths, (list, tuple)):
                raise ValueError("PDF paths must be a path or a list of paths.")

            print("\n=== Multimodal PDF Ingestion ===")

            for pdf_path in pdf_paths:
                try:
                    extracted = self.pdf_ingestor.extract(pdf_path)
                    pdf_documents.append(extracted)

                    print(
                        f"Extracted {extracted['total_pages']} pages and "
                        f"{extracted['total_figures']} figures from "
                        f"{extracted['source_pdf']}"
                    )
                except Exception as error:
                    pdf_documents.append({
                        "source_pdf": str(pdf_path),
                        "status": "failed",
                        "error": f"{type(error).__name__}: {error}",
                    })
                    print(f"PDF ingestion failed for {pdf_path}: {error}")

        plan = self.planner.create_plan(research_question)

        print("\n=== Scientific Discovery Research Plan ===")
        print(f"\nResearch question: {plan['research_question']}")
        print(f"\nObjective: {plan['objective']}")

        for section, heading in [
            ("subquestions", "Research subquestions"),
            ("methods", "Proposed research methods"),
            ("next_steps", "Next steps"),
        ]:
            print(f"\n{heading}:")
            for index, item in enumerate(plan[section], start=1):
                print(f"{index}. {item}")

        print("\n=== Scientific Literature Search ===")

        try:
            # Retrieve papers from the configured literature sources.
            papers = self.multi_source_retriever.search(
                research_question,
                max_results=3,
            )

            if not papers:
                print("No papers were found for this query.")

                publication_verification = {
                    "status": "no_papers_retrieved",
                    "provider_configured": (
                        getattr(self.publication_verifier, "provider", None)
                        is not None
                    ),
                    "retrieved_count": 0,
                    "verified_count": 0,
                    "rejected_count": 0,
                    "rejected_papers": [],
                    "policy": (
                        "Only publications with matching Crossref metadata and "
                        "linked pre-publication referee/editor evidence may be "
                        "used as literature evidence."
                    ),
                }

                insufficient_result = {
                    "research_question": research_question,
                    "publication_verification": publication_verification,
                    "pdf_ingestion": {
                        "status": (
                            "not_requested" if not pdf_documents
                            else (
                                "failed" if all(
                                    item.get("status") == "failed"
                                    for item in pdf_documents
                                )
                                else (
                                    "partial" if any(
                                        item.get("status") == "failed"
                                        for item in pdf_documents
                                    ) else "completed"
                                )
                            )
                        ),
                        "documents": pdf_documents,
                        "used_as_hypothesis_evidence": False,
                    },
                    "research_plan": plan,
                    "literature_review": {
                        "role": "Literature Reviewer",
                        "research_question": research_question,
                        "paper_count": 0,
                        "evidence": [],
                    },
                    "analyzed_papers": [],
                    "research_summary": {
                        "research_question": research_question,
                        "paper_count": 0,
                        "summary": "No papers were retrieved from the configured literature sources.",
                        "common_themes": [],
                    },
                    "hypothesis_generation": {
                        "role": "Hypothesis Generator",
                        "research_question": research_question,
                        "hypotheses": [],
                        "status": "skipped_insufficient_verified_evidence",
                        "gemini_assistance": {
                            "enabled": self.hypothesis_generator.gemini_client is not None,
                            "used_count": 0,
                            "fallback_count": 0,
                            "status": "not_used",
                        },
                        "notice": (
                            "Hypothesis generation was skipped because no "
                            "literature papers were retrieved."
                        ),
                    },
                    "experiment_specification": {
                        "status": "skipped_insufficient_verified_evidence",
                        "code": "",
                    },
                    "code_execution": {
                        "status": "skipped_insufficient_verified_evidence",
                        "output": "",
                        "error": "Experiment execution was skipped because no papers were retrieved.",
                    },
                    "holdout_evaluation": holdout_evaluation,
                    "statistical_critic": statistical_critic_result,
                    "retrieved_evidence": [],
                    "evidence_retrieval": {
                        "method": "none",
                        "status": "skipped_insufficient_verified_evidence",
                        "fallback_used": False,
                        "fallback_reason": "no_papers_retrieved",
                        "papers_retrieved": 0,
                    },
                }

                insufficient_result["workflow_status"] = "insufficient_evidence"
                insufficient_result["execution_metrics"] = self._build_execution_metrics(workflow_started_at)
                try:
                    output_path = self.result_exporter.export_json(
                        insufficient_result
                    )
                    print(
                        "Insufficient-evidence report exported to: "
                        f"{output_path}"
                    )
                except (OSError, TypeError, ValueError) as error:
                    print(f"Research result export failed: {error}")
                    return False

                print("\nResearch workflow completed.")
                return True

            # Check every source record before it can enter ChromaDB,
            # literature analysis, or hypothesis generation. Upstream flags
            # are ignored; only configured provider evidence can authorize it.
            verified_papers = []
            rejected_papers = []
            for paper in papers:
                verification = self.publication_verifier.verify(paper)
                if (
                    isinstance(verification, dict)
                    and verification.get("verified") is True
                    and PublicationVerifier.is_verified_record(
                        verification.get("paper")
                    )
                ):
                    verified_papers.append(verification["paper"])
                else:
                    rejected_papers.append({
                        "title": paper.get("title", "Untitled")
                        if isinstance(paper, dict) else "Invalid paper record",
                        "source": paper.get("source", "Unknown")
                        if isinstance(paper, dict) else "Unknown",
                        "doi": paper.get("doi", "")
                        if isinstance(paper, dict) else "",
                        "pmid": paper.get("pmid", "")
                        if isinstance(paper, dict) else "",
                        "reason": verification.get("reason", "verification_failed")
                        if isinstance(verification, dict)
                        else "invalid_verification_result",
                    })

            publication_verification = {
                "status": (
                    "verified_records_available"
                    if verified_papers
                    else "insufficient_verified_evidence"
                ),
                "provider_configured": (
                    getattr(self.publication_verifier, "provider", None)
                    is not None
                ),
                "retrieved_count": len(papers),
                "verified_count": len(verified_papers),
                "rejected_count": len(rejected_papers),
                "rejected_papers": rejected_papers,
                "policy": (
                    "Only publications with matching Crossref metadata and "
                    "linked pre-publication referee/editor evidence may be "
                    "used as literature evidence."
                ),
            }

            verified_papers = unique_publications(verified_papers)
            publication_verification["unique_verified_retrieval_count"] = len(verified_papers)
            if not verified_papers:
                print(
                    "No papers met the configured Crossref peer-review evidence "
                    "policy. Hypothesis generation and experiment execution are skipped."
                )
                empty_review = {
                    "role": "Literature Reviewer",
                    "research_question": research_question,
                    "paper_count": 0,
                    "evidence": [],
                }
                insufficient_result = {
                    "research_question": research_question,
                    "publication_verification": publication_verification,
                    "pdf_ingestion": {
                        "status": (
                            "not_requested" if not pdf_documents
                            else (
                                "failed" if all(
                                    item.get("status") == "failed"
                                    for item in pdf_documents
                                )
                                else (
                                    "partial" if any(
                                        item.get("status") == "failed"
                                        for item in pdf_documents
                                    ) else "completed"
                                )
                            )
                        ),
                        "documents": pdf_documents,
                        "used_as_hypothesis_evidence": False,
                    },
                    "research_plan": plan,
                    "literature_review": empty_review,
                    "analyzed_papers": [],
                    "research_summary": {
                        "research_question": research_question,
                        "paper_count": 0,
                        "summary": (
                            "No publications met the configured Crossref "
                            "peer-review evidence policy."
                        ),
                        "common_themes": [],
                    },
                    "hypothesis_generation": {
                        "role": "Hypothesis Generator",
                        "research_question": research_question,
                        "hypotheses": [],
                        "status": "skipped_insufficient_verified_evidence",
                        "gemini_assistance": {
                            "enabled": self.hypothesis_generator.gemini_client is not None,
                            "used_count": 0,
                            "fallback_count": 0,
                            "status": "not_used",
                        },
                        "notice": (
                            "Hypothesis generation was stopped because no "
                            "papers met the configured Crossref peer-review evidence policy."
                        ),
                    },
                    "experiment_specification": {
                        "status": "skipped_insufficient_verified_evidence",
                        "code": "",
                    },
                    "code_execution": {
                        "status": "skipped_insufficient_verified_evidence",
                        "output": "",
                        "error": (
                            "Experiment execution was skipped because no "
                            "literature evidence met the configured peer-review policy."
                        ),
                    },
                    "holdout_evaluation": holdout_evaluation,
                    "statistical_critic": statistical_critic_result,
                    "retrieved_evidence": [],
                    "evidence_retrieval": {
                        "method": "none",
                        "status": "skipped_insufficient_verified_evidence",
                        "fallback_used": False,
                        "fallback_reason": None,
                        "papers_retrieved": 0,
                    },
                }
                insufficient_result["workflow_status"] = "insufficient_evidence"
                insufficient_result["execution_metrics"] = self._build_execution_metrics(workflow_started_at)
                try:
                    output_path = self.result_exporter.export_json(
                        insufficient_result
                    )
                    print(
                        "Insufficient-evidence report exported to: "
                        f"{output_path}"
                    )
                except (OSError, TypeError, ValueError) as error:
                    print(f"Research result export failed: {error}")
                    return False
                print("\nResearch workflow completed.")
                return True

            # Store papers and retrieve semantically relevant evidence.
            retrieved_evidence = []
            evidence_retrieval = {
                "method": "direct_literature",
                "status": "not_attempted",
                "fallback_used": False,
                "fallback_reason": None,
                "papers_retrieved": 0,
            }

            try:
                if self.vector_store is None:
                    import os
                    backend = os.getenv("ASD_VECTOR_BACKEND", "chroma").lower()
                    if backend == "milvus":
                        from src.agent.milvus_vector_store import MilvusScientificVectorStore
                        self.vector_store = MilvusScientificVectorStore(
                            publication_verifier=self.publication_verifier
                        )
                        print("Vector database backend: Milvus Lite")
                    elif backend == "chroma":
                        self.vector_store = ScientificVectorStore(
                            publication_verifier=self.publication_verifier
                        )
                        print("Vector database backend: ChromaDB")
                    else:
                        raise ValueError(f"Unsupported vector backend: {backend}")

                stored_count = self.vector_store.add_papers(verified_papers)

                print(
                    "\nPapers added or updated in vector store: "
                    f"{stored_count}"
                )

                retrieved_candidates = self.vector_store.search(
                    research_question,
                    n_results=3,
                )

                # Reverify vector-store candidates with the configured provider.
                # Stored verification metadata alone is not sufficient.
                retrieved_evidence = []

                for paper in retrieved_candidates:
                    verification = self.publication_verifier.verify(paper)

                    if (
                        isinstance(verification, dict)
                        and verification.get("verified") is True
                        and PublicationVerifier.is_verified_record(
                            verification.get("paper")
                        )
                    ):
                        retrieved_evidence.append(verification["paper"])

                print(
                    "Relevant papers retrieved from vector store: "
                    f"{len(retrieved_evidence)}"
                )

                retrieved_evidence = unique_publications(retrieved_evidence)
                if retrieved_evidence:
                    evidence_retrieval = {
                        "method": "vector_store",
                        "status": "success",
                        "fallback_used": False,
                        "fallback_reason": None,
                        "papers_retrieved": len(retrieved_evidence),
                    }
                else:
                    evidence_retrieval = {
                        "method": "direct_literature",
                        "status": "fallback_empty_vector_search",
                        "fallback_used": True,
                        "fallback_reason": (
                            "Vector store search returned no papers."
                        ),
                        "papers_retrieved": 0,
                    }

            except Exception as error:
                # Preserve the workflow and record why vector retrieval failed.
                print(f"Vector store unavailable: {error}")
                retrieved_evidence = []
                evidence_retrieval = {
                    "method": "direct_literature",
                    "status": "fallback_vector_store_unavailable",
                    "fallback_used": True,
                    "fallback_reason": (
                        f"{type(error).__name__}: {error}"
                    ),
                    "papers_retrieved": 0,
                }

            # Prefer semantically retrieved evidence when available.
            # Record when the workflow falls back to the original papers.
            review_papers = unique_publications(retrieved_evidence or verified_papers)
            publication_verification["unique_verified_review_count"] = len(review_papers)

            from langchain_core.runnables import RunnableLambda

            def review_stage(state):
                review = self.literature_reviewer.review(
                    research_question,
                    max_results=3,
                    papers=review_papers,
                )
                analyzed = review["_analyzed_papers"]

                print("\n=== Literature Reviewer ===")
                print(f"Papers reviewed: {review['paper_count']}")

                print("\n=== Analyzed Research Findings ===")
                for index, paper in enumerate(analyzed, start=1):
                    print(f"\n{index}. {paper.get('title', 'Untitled')}")
                    print(
                        "   Relevance score: "
                        f"{paper.get('relevance_score', 0)}%"
                    )

                    authors = paper.get("authors", [])
                    if isinstance(authors, list):
                        authors_text = ", ".join(
                            str(author) for author in authors
                        )
                    else:
                        authors_text = str(authors or "")

                    print(f"   Authors: {authors_text}")
                    print(f"   Published: {paper.get('published', '')}")
                    print(f"   URL: {paper.get('url', '')}")
                    print(f"   Source: {paper.get('source', 'Unknown')}")

                    findings = paper.get("key_findings", [])
                    print("   Key findings:")
                    if findings:
                        for finding in findings:
                            print(f"   - {finding}")
                    else:
                        print("   No key findings extracted.")

                    print(f"   Abstract: {paper.get('abstract', '')}")

                report = self.findings_analyzer.create_research_summary(
                    research_question,
                    analyzed,
                )

                literature_review = {
                    "role": review["role"],
                    "research_question": review["research_question"],
                    "paper_count": review["paper_count"],
                    "evidence": review["evidence"],
                }
                return {**state, "review": review, "analyzed": analyzed, "report": report, "literature_review": literature_review}

            def hypothesis_stage(state):
                literature_review = state["literature_review"]
                hypothesis_result = self.hypothesis_generator.generate(
                    research_question,
                    literature_review,
                )

                print("\n=== Hypothesis Generator ===")
                hypotheses = hypothesis_result["hypotheses"]
                print(f"Candidate hypotheses generated: {len(hypotheses)}")

                for index, item in enumerate(hypotheses, start=1):
                    print(f"{index}. {item['hypothesis']}")
                    print(
                        "   Supporting paper: "
                        f"{item['supporting_title']}"
                    )
                    print(
                        "   Validation status: "
                        f"{item['validation_status']}"
                    )
                return {**state, "hypothesis_result": hypothesis_result, "hypotheses": hypotheses}

            def execution_stage(state):
                literature_review = state["literature_review"]
                hypotheses = state["hypotheses"]
                # Build a reproducible baseline from the current research context.
                experiment_specification = self.experiment_builder.build(
                    research_question,
                    hypotheses=hypotheses,
                    evidence=literature_review.get("evidence", []),
                    dataset=dataset,
                )
                experiment_code = experiment_specification["code"]

                if self.feedback_loop is not None:
                    execution_status = self.feedback_loop.run(
                        experiment_code,
                        timeout_seconds=30,
                        max_attempts=3,
                    )
                else:
                    execution_status = self.code_executor.execute(
                        experiment_code,
                        timeout_seconds=30,
                    )
                return {**state, "experiment_specification": experiment_specification, "experiment_code": experiment_code, "execution_status": execution_status}

            def review_with_checkpoint(state):
                if recovery is None:
                    return review_stage(state)
                # The retrieval and authoritative verification above always run.
                output = recovery.stage("literature_review", review_papers,
                                        lambda: review_stage(state))
                recovery.remember_context(output["literature_review"])
                return output

            def hypothesis_with_checkpoint(state):
                if recovery is None:
                    return hypothesis_stage(state)
                return recovery.stage("hypothesis_generation", state,
                                      lambda: hypothesis_stage(state))

            def execution_with_checkpoint(state):
                if recovery is None:
                    return execution_stage(state)
                return recovery.stage("code_execution", state,
                                      lambda: execution_stage(state),
                                      completed=lambda out: out["execution_status"].get("status") == "success")

            workflow = (
                RunnableLambda(review_with_checkpoint, name="Literature Reviewer")
                | RunnableLambda(hypothesis_with_checkpoint, name="Hypothesis Generator")
                | RunnableLambda(execution_with_checkpoint, name="Code Executor")
            )

            print("\nOrchestration: LangChain LCEL")
            state = workflow.invoke({})

            review = state["review"]
            analyzed = state["analyzed"]
            report = state["report"]
            literature_review = state["literature_review"]
            hypothesis_result = state["hypothesis_result"]
            hypotheses = state["hypotheses"]
            experiment_specification = state["experiment_specification"]
            experiment_code = state["experiment_code"]
            execution_status = state["execution_status"]

            import os
            from src.agent.experiment_router import (
                ScientificExperimentRouter
            )

            def route_experiment():
                return ScientificExperimentRouter().run(
                    question=research_question,
                    hypotheses=hypotheses,
                    evidence=literature_review.get("evidence", []),
                    sandbox=self.code_executor.sandbox,
                    enabled=os.getenv("ASD_AUTO_EXPERIMENTS", "0") == "1"
                )

            if recovery is None:
                hypothesis_experiment = route_experiment()
            else:
                hypothesis_experiment = recovery.stage(
                    "autonomous_experiment", {"hypotheses": hypotheses, "evidence": literature_review.get("evidence", [])},
                    route_experiment, completed=lambda out: out.get("status") == "completed")

            print("\n=== Scientific Experiment Router ===")
            print("Status:", hypothesis_experiment["status"])


            print("\n=== Statistical Critic ===")
            print(f"Statistical evaluation status: {statistical_critic_result['status']}")
            print(statistical_critic_result.get("interpretation", "No statistical interpretation available."))

            print("\n=== Code Executor ===")
            print(f"Execution status: {execution_status['status']}")

            execution_error = execution_status.get("error")
            nested_result = execution_status.get("result")
            if not execution_error and isinstance(nested_result, dict):
                execution_error = nested_result.get("error")

            if execution_error:
                print(execution_error)

            if "attempts" in execution_status:
                print(
                    "Execution attempts: "
                    f"{len(execution_status['attempts'])}"
                )

            print("\n=== Scientific Research Summary ===")
            print(f"Papers analyzed: {report['paper_count']}")
            print(f"\nSummary: {report['summary']}")

            print("\nCommon research themes:")
            common_themes = report.get("common_themes", [])
            if common_themes:
                for theme in common_themes:
                    print(
                        f"- {theme['theme']} "
                        f"({theme['paper_count']} papers)"
                    )
            else:
                print("No common themes identified.")

            export_data = {
                "research_question": research_question,
                "publication_verification": publication_verification,
                "pdf_ingestion": {
                    "status": (
                        "not_requested"
                        if not pdf_documents
                        else (
                            "failed"
                            if all(
                                document.get("status") == "failed"
                                for document in pdf_documents
                            )
                            else (
                                "partial"
                                if any(
                                    document.get("status") == "failed"
                                    for document in pdf_documents
                                )
                                else "completed"
                            )
                        )
                    ),
                    "documents": pdf_documents,
                    "used_as_hypothesis_evidence": False,
                },
                "research_plan": plan,
                "literature_review": literature_review,
                "analyzed_papers": analyzed,
                "research_summary": report,
                "hypothesis_generation": hypothesis_result,
                "experiment_specification": experiment_specification,
                "hypothesis_experiment": hypothesis_experiment,
                "code_execution": execution_status,
                "holdout_evaluation": holdout_evaluation,
                "statistical_critic": statistical_critic_result,
                "retrieved_evidence": retrieved_evidence,
                "evidence_retrieval": evidence_retrieval,
            }

            outcome = workflow_outcome(execution_status, hypothesis_experiment)
            export_data["workflow_status"] = outcome
            export_data["execution_metrics"] = self._build_execution_metrics(workflow_started_at)
            try:
                output_path = self.result_exporter.export_json(export_data)
                print(
                    "\nResearch results exported to: "
                    f"{output_path}"
                )
            except (OSError, TypeError, ValueError) as error:
                print(f"Research result export failed: {error}")
                return False

        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
        ) as error:
            print(f"Research workflow interrupted: {error}")
            return False

        if outcome != "completed":
            print("\nResearch workflow incomplete; inspect the execution report.")
            return False
        print("\nResearch workflow completed.")
        return True


if __name__ == "__main__":
    sandbox = DockerSandbox()
    agent = ScientificDiscoveryAgent(sandbox=sandbox)
    agent.run("How can AI accelerate scientific discovery?")
