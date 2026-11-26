# Autonomous Multimodal Scientific Discovery Agent

## Final architecture report

**DSML internship, Project 1 | Zaalima Development Pvt. Ltd. | 26 November 2026**

### 1. Executive summary

This prototype combines evidence retrieval, hypothesis formulation, restricted Python execution, code revision, multimodal ingestion and scientific evaluation. Its demonstrated end-to-end case uses real Tox21 molecular data and an automatically selected SR-p53 assay classification experiment. The system is a bounded research prototype, not a universal autonomous scientist.

### 2. Logical architecture

```mermaid
flowchart TD
  UI[Streamlit dashboard] --> PLAN[Research planner]
  UI --> PDF[Multimodal PDF ingestion]
  PDF --> MEM[Research memory and reports]
  PLAN --> RET[arXiv, PubMed, Crossref retrieval]
  RET --> VER[Provider-backed publication verification]
  VER --> VDB[Milvus Lite or ChromaDB]
  VDB --> REV[LangChain Literature Reviewer]
  REV --> HYP[Gemini Hypothesis Generator]
  HYP --> EXEC[LangChain Code Executor]
  EXEC --> BOX[Restricted Docker sandbox]
  BOX --> RL[Contextual bandit code revision]
  RL --> BOX
  EXEC --> ROUTE[Supported experiment router]
  ROUTE --> ML[Docker molecular ML training]
  ML --> STAT[Holdout evaluation and bootstrap]
  UI --> CSV[Independent dataset Statistical Critic]
  CSV --> MEM
  STAT --> MEM
  MEM --> OUT[JSON and LaTeX reports]
```

This diagram is logical rather than a strict execution timeline: independent dataset statistics and PDF ingestion may precede the LangChain sequence; the supported experiment router follows the three-stage chain. The code-revision feedback loop applies to generated code, not automatically to the separate Tox21 trainer.

### 3. Components and design decisions

| Component | Implementation |
|---|---|
| Interface | Streamlit dashboard, research questions, PDF and CSV inputs |
| Orchestration | LangChain Core LCEL; reviewer, hypothesis generator, executor |
| Literature | arXiv, PubMed and Crossref; review-first fallback |
| Verification | Provider-backed linked pre-publication review evidence |
| Vector RAG | Milvus Lite demonstration; ChromaDB default/alternative |
| Models | Gemini text and vision capabilities |
| Isolation | Restricted Docker Python container |
| Learning | Contextual bandit for revision strategy selection |
| Molecular ML | RDKit descriptors, logistic regression, scikit-learn evaluation |
| Statistics | SciPy paired critic; scaffold bootstrap for molecular study |
| Memory/reporting | Persistent research context, JSON and LaTeX |
| Source control | GitHub feature branch and logical implementation commits |

The strict publication policy admits records with matching publication metadata and registered pre-publication review evidence. It can exclude otherwise peer-reviewed papers when metadata is incomplete. Papers are reverified before use, including vector retrieval. Peer review does not guarantee scientific accuracy or relevance.

Literature updates are triggered by research requests; periodic continuous ingestion remains unimplemented. Milvus Lite was selected as a local vector backend for the available development environment. The live autonomous run retrieved three papers without fallback. Regression tests use the default ChromaDB configuration.

### 4. Execution security and learning

Docker execution uses disabled external networking, a read-only root filesystem, non-root execution, dropped Linux capabilities, no-new-privileges, CPU/memory/process limits, execution timeouts and bounded output capture. Selected controls were exercised live; no formal proof of resistance to every container escape is claimed.

A contextual bandit chooses revision strategies based on error context and execution feedback. A live NameError example was corrected with Gemini and successful execution rewarded the strategy. The policy can persist its learned values; it does not retrain Gemini, and execution success is not scientific correctness. Learning improvement across diverse tasks has not been established.

### 5. Multimodal ingestion, context and statistics

PyMuPDF extracts text and images from scientific PDFs, and Gemini assists visual interpretation. Persistent sessions store research context, hypotheses, workflow progress and results. Multi-day coherence and context optimization have not been independently benchmarked. The Statistical Critic computes paired comparisons, p-values and confidence intervals for applicable prediction datasets. The Tox21 trainer independently computes classification metrics and scaffold-level uncertainty.

### 6. Demonstrated molecular experiment

A verified literature-linked hypothesis triggered a predefined molecular experiment. The generated literature hypothesis concerned stacked models; the actual experiment tests a narrower logistic regression hypothesis on SR-p53 assay activity. The broader claim was not validated.

| Metric | Observed result |
|---|---:|
| Training molecules | 5951 |
| Holdout molecules | 708 |
| Scaffold overlap | 0 |
| Baseline AUROC | 0.5000 |
| Model AUROC | 0.6881 |
| Baseline average precision | 0.0847 |
| Model average precision | 0.1437 |
| AUROC 95% scaffold bootstrap interval | 0.5920–0.7818 |
| Valid bootstrap replicates | 300 |

Holdout labels were retained on the host. Model training and prediction occurred in the Docker sandbox. The automatic run reproduced the original metrics on the same dataset and split; this is a reproducibility check, not external validation. The single assay does not establish human toxicity.

### 7. Paper holdout evaluation

The pilot used one support paper and two withheld publications with no DOI overlap. Gemini-assisted scoring gave 3/12 points (25%). The benchmark was small, domain-mismatched, and included an execution timeout. Human authorship was not independently verified. The score is preserved as a baseline, not evidence of strong generalization. The full local corpus is not distributed; the evidence manifest records source DOIs.

### 8. Dashboard and software verification

The dashboard traces workflow stages, citations, candidate hypotheses, execution and statistical results; downloadable JSON and LaTeX reports are available. Runtime duration is tracked, but API tokens and monetary costs remain unavailable.

Final regression run: 285 tests and 45 subtests passed, 0 failures, 18 dependency deprecation warnings; dependency check passed. Live integration demonstrations separately exercised Milvus and automatic experiment routing. The shared research_results.json export can be overwritten by tests, so evidence is stored separately. Automatic workflow metadata was recovered from the recorded terminal output after testing, while the experimental metrics were recovered from the separate saved JSON and compared with the original run.

### 9. Requirements and outstanding limitations

| Internship requirement | Demonstrated status |
|---|---|
| Multi-agent orchestration and Milvus/Pinecone | LangChain and Milvus Lite demonstrated |
| arXiv/PubMed ingestion | On-demand; scheduled updates pending |
| Peer-reviewed RAG | Strict provider-backed evidence filter implemented |
| Docker execution and ML training | Live demonstration; formal breakout assessment pending |
| RL self-debugging | Live contextual-bandit revision example |
| Multimodal ingestion | PDF extraction and vision interpretation demonstrated |
| Statistical critic | Paired tests and confidence intervals implemented |
| Long-running memory | Persistent sessions; multi-day benchmark pending |
| LaTeX synthesis | Export implemented; compilation not verified here |
| Dashboard logic, citations, costs | Logic/citations implemented; monetary costs pending |
| Recent human-authored paper holdout | Small 25% pilot; authorship not independently checked |
| Reports | This report and simulated paper included |
| Daily GitHub commits | Actual history must be checked against internship requirements |

### 10. Evidence and future work

- [Reproducibility manifest](evidence/reproducibility_manifest.json)
- [Molecular experiment](evidence/toxicity_experiment_results.json)
- [Automatic experiment](evidence/autonomous_experiment_results.json)
- [Paper benchmark summary](evidence/paper_benchmark_summary.json)

Priorities: scheduled ingestion, stronger relevance filtering, broader experiment routing, stronger models and external holdouts, larger human-reviewed paper benchmarks, API accounting, test-output isolation, connection lifecycle management and formal security assessment.

Repository: https://github.com/maheshgrandhi22/ASD-Agent-Scientific-Discovery
