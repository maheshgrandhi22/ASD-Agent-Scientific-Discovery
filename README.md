# Grand ASD-Agent
## Autonomous Multimodal Scientific Discovery Agent

An AI-assisted scientific research workflow that combines literature retrieval, evidence-grounded hypothesis generation, experimental code execution, statistical evaluation, and research reporting.

The project is developed for DSML Project 1. Its goal is to provide a modular research assistant that can help investigate scientific questions while preserving evidence provenance, execution safety, and explicit limitations.

## 1. Architecture

The discovery workflow coordinates three principal agent responsibilities:

1. **Literature Reviewer** – retrieves and organizes relevant scientific literature.
2. **Hypothesis Generator** – proposes evidence-grounded candidate hypotheses, with optional Gemini assistance.
3. **Code Executor** – coordinates experimental code execution through the configured execution environment.

The main orchestration component is `ScientificDiscoveryAgent`.

Supporting components provide publication verification, vector retrieval, PDF processing, statistical analysis, experiment evaluation, persistent research-session memory, and report generation.

## 2. Implemented Capabilities

### Literature retrieval and evidence management

- Searches arXiv and PubMed through separate retrieval components.
- Combines results through a multi-source literature retriever.
- Uses query strategies for baseline research, correction methods, and independent evaluation.
- Normalizes and deduplicates retrieved records using available identifiers and metadata.
- Uses ChromaDB for scientific literature vector storage and retrieval.
- Tracks retrieval provenance and source information.
- Applies strict publication verification before treating records as verified peer-reviewed evidence.

**Important:** DOI presence, arXiv inclusion, PubMed inclusion, or bibliographic metadata alone does not establish peer-review verification.

### Publication verification

The default Crossref provider applies a fail-closed policy.

A record must satisfy the configured checks, including:

- Matching article DOI and title.
- Crossref publication type `journal-article`.
- A publication venue.
- A linked review record whose relation targets the exact article DOI.
- A pre-publication review stage.
- An explicitly classified `referee-report`.
- A DOI belonging to the referee report itself.

An editor report or explicit acceptance recommendation is not required.

Missing or incomplete evidence, identifier mismatches, and provider errors leave a record unverified.

Crossref review metadata is deposited by publishers or members. It is documentary evidence of a registered review record, not independent proof of research quality or scientific correctness. Legitimate peer-reviewed articles may remain unverified when the required records are unavailable.

The provider requires a DOI. PMID-only records cannot pass this Crossref verification policy.

### Hypothesis generation and Gemini assistance

- Generates candidate hypotheses from available literature evidence.
- Supports optional Gemini-assisted hypothesis refinement.
- Preserves deterministic fallback behavior when Gemini is unavailable or fails.
- Records whether Gemini assistance was enabled, used, or replaced by fallback behavior.
- Includes an optional Gemini code-revision component for execution-error recovery.

Generated hypotheses are candidates for investigation. They are not automatically established scientific findings.

### Multimodal PDF ingestion

- Extracts text and figures from uploaded scientific PDFs using PyMuPDF.
- Supports optional Gemini-based image analysis of extracted figures.
- Records PDF ingestion status and available extraction information.
- Keeps extracted PDF material distinguishable from verified peer-reviewed literature evidence.

Figure interpretation may be unavailable when Gemini is not configured or when image analysis fails. Extracting a figure does not independently validate its scientific interpretation.

### Experimental execution and feedback

- Builds experiment specifications from the research workflow.
- Provides a Docker-based execution sandbox.
- Supports execution feedback and code-revision attempts after eligible execution failures.
- Uses execution restrictions intended to reduce container privileges and limit resource access.

The configured Docker sandbox uses a non-root execution identity, disabled networking, a read-only filesystem, resource limits, and additional container security restrictions.

A successful execution demonstrates that the submitted program ran under the configured environment. It does not prove that the experiment is scientifically valid.

### Statistical Critic

The Statistical Critic supports paired comparisons of baseline and candidate prediction errors.

Implemented analysis includes:

- Mean absolute error (MAE).
- Paired t-test.
- Confidence intervals.
- Shapiro-Wilk normality diagnostic.
- Wilcoxon signed-rank test.
- Small-sample warnings and interpretation limitations.

Statistical significance is not proof of a scientific hypothesis. Results depend on the supplied observations, assumptions, sample size, and experimental design.

### Independent holdout evaluation

The HoldoutEvaluator supports separate evaluation of rows explicitly marked as `holdout`, alongside training data marked as `train`.

The expected dataset fields are:

- `observed`
- `baseline_prediction`
- `candidate_prediction`
- `data_split`

The evaluator checks numeric values and split labels and calculates holdout error metrics when sufficient valid observations are available.

**Limitation:** The evaluator does not independently establish dataset provenance, prevent all forms of data leakage, or prove that a supplied holdout set is genuinely independent. A documented external benchmark with reproducible provenance is still needed for a strong independent evaluation claim.

### Research memory, tracing, and reporting

- Stores research-session information in the configured local session-memory directory.
- Provides workflow-stage tracing and status reporting.
- Exports research results as structured JSON.
- Generates structured LaTeX report source (`.tex`).

Workflow tracing records stages and their statuses; it is not a complete dynamic reasoning tree.

The LaTeX generator produces source content. Successful PDF compilation has not been established as part of the current implementation.

Actual token consumption and API cost measurement have not been demonstrated. Status fields for these metrics must not be interpreted as measured usage or costs.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application and agent implementation |
| Requests | External API communication |
| arXiv API | Scientific literature retrieval |
| PubMed | Biomedical literature retrieval |
| Crossref REST API | Publication and review metadata verification |
| ChromaDB | Vector storage and retrieval |
| PyMuPDF | PDF text and figure extraction |
| SciPy | Statistical analysis |
| Streamlit | Interactive research dashboard |
| Gemini API | Optional hypothesis, code-revision, and figure-analysis assistance |
| Docker | Isolated experimental execution |
| unittest | Automated testing |
| Git and GitHub | Version control |

The agent roles are implemented using project-specific Python components. LangChain or AutoGen integration is not currently claimed.

## 4. Project Structure

```text
autonomous-scientific-discovery-agent/
├── app.py
├── input_validator.py
├── requirements.txt
├── README.md
├── research_results.json
├── scripts/
│   └── verify_external_integrations.py
├── src/
│   ├── main.py
│   └── agent/
│       ├── agent_roles.py
│       ├── crossref_peer_review_provider.py
│       ├── discovery_agent.py
│       ├── docker_sandbox.py
│       ├── experiment_builder.py
│       ├── experiment_feedback_loop.py
│       ├── findings_analyzer.py
│       ├── gemini_client.py
│       ├── gemini_code_reviser.py
│       ├── holdout_evaluator.py
│       ├── latex_report_generator.py
│       ├── literature_retriever.py
│       ├── multimodal_ingestion.py
│       ├── multi_source_literature_retriever.py
│       ├── publication_verifier.py
│       ├── pubmed_retriever.py
│       ├── research_planner.py
│       ├── research_session_memory.py
│       ├── result_exporter.py
│       ├── statistical_critic.py
│       ├── vector_store.py
│       └── workflow_trace.py
└── tests/
    └── test_*.py
```

Generated data, vector databases, and research-session files are stored separately from the source modules.

## 5. Installation

### Requirements

- Python 3.12 or a compatible supported Python environment.
- Git.
- Docker Desktop for sandboxed experimental execution.
- A Gemini API key only when Gemini-assisted functionality is required.

### Clone the repository

```powershell
git clone https://github.com/maheshgrandhi22/ASD-Agent-Scientific-Discovery.git
cd ASD-Agent-Scientific-Discovery
```

### Create and activate a virtual environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
py -m pip install -r requirements.txt
```

The direct dependencies are:

```text
requests>=2.31,<3
chromadb>=1.0,<2
scipy>=1.14,<2
streamlit>=1.66,<2
PyMuPDF>=1.28,<2
```

## 6. Configuration

Gemini assistance is optional.

In Windows PowerShell, configure the API key for the current terminal session:

```powershell
$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

Do not commit API keys or other secrets to Git.

Without a configured Gemini key, deterministic fallback behavior is available for supported hypothesis-generation paths. Gemini-specific figure analysis and code revision are unavailable.

Docker Desktop must be installed and running for the dashboard's Docker-based experimental execution.

## 7. Running the Application

### Command-line workflow

From the project root:

```powershell
py -m src.main
```

Enter a research question when prompted.

### Streamlit dashboard

From the project root:

```powershell
py -m streamlit run app.py --server.port 8502
```

Open the local Streamlit address displayed in the terminal, normally:

```text
http://localhost:8502
```

The dashboard provides research-question input, literature and hypothesis results, experiment execution, PDF ingestion, statistical evaluation, and result reporting.

The dashboard's available functionality depends on the configured external services, local environment, and uploaded inputs.

### Dataset input

The experiment dataset CSV uses these required columns:

```text
observed,baseline_prediction,candidate_prediction
```

For holdout evaluation, include a `data_split` column with `train` or `holdout` values.

Example:

```csv
observed,baseline_prediction,candidate_prediction,data_split
10,12,10.5,train
15,17,15.2,train
20,23,20.1,holdout
```

This is an illustrative input format, not a validated scientific benchmark.

## 8. Testing and Validation

Run the complete unit-test suite:

```powershell
py -m unittest discover -s tests -v
```

Compile-check the project:

```powershell
py -m compileall -q src tests app.py
```

Check Git whitespace and patch errors:

```powershell
git diff --check
```

These checks provide evidence of software correctness within the tested cases. They do not establish scientific validity or guarantee the correctness of every external API response.

### External integration smoke checks

Run:

```powershell
py scripts/verify_external_integrations.py
```

The script checks Crossref API connectivity and ChromaDB metadata-filter behavior using a temporary database.

It does not modify the persistent project vector database.

A successful Crossref metadata request demonstrates API connectivity and metadata retrieval only. The separate strict peer-review verification result must also satisfy the project's evidence policy.

A successful smoke check is not a substitute for the full automated test suite.

## 9. Important Scientific and Engineering Limitations

The current implementation should be evaluated with the following distinctions:

- Candidate hypotheses are not experimentally established discoveries.
- Peer-review metadata verification is not a complete research-integrity audit.
- Crossref evidence availability is incomplete across publishers and journals.
- Statistical significance does not establish scientific truth or causality.
- Holdout evaluation does not independently establish dataset provenance or rule out leakage.
- PDF figure extraction and optional image interpretation do not guarantee correct scientific interpretation.
- Workflow tracing is stage-based, not a complete reasoning-tree visualization.
- LaTeX source generation is implemented; PDF compilation remains unverified.
- Actual token and API cost measurement has not been demonstrated.
- LangChain or AutoGen orchestration is not currently claimed.
- Independent evaluation against a documented holdout set of human-authored research papers remains a separate validation requirement.

## 10. DSML Project 1 Implementation Status

| Requirement area | Current implementation status |
|---|---|
| Literature Reviewer, Hypothesis Generator, Code Executor roles | Implemented as custom Python components |
| arXiv and PubMed retrieval | Implemented |
| Vector database | ChromaDB integration implemented |
| Peer-reviewed evidence grounding | Strict Crossref verification implemented, with coverage limitations |
| Secure Docker execution | Implemented with configured container restrictions |
| Execution feedback and code revision | Implemented, including optional Gemini revision |
| Multimodal PDF processing | Text and figure extraction implemented; optional Gemini image analysis |
| Statistical Critic | Implemented with paired statistical comparisons |
| Persistent research-session memory | Implemented |
| Streamlit dashboard | Implemented |
| LaTeX report source generation | Implemented; PDF compilation unverified |
| Full dynamic reasoning-tree visualization | Not established |
| Measured token usage and API costs | Not established |
| Independent human-authored-paper benchmark | Not yet demonstrated with documented provenance |
| LangChain or AutoGen framework integration | Not implemented or claimed |

This status table distinguishes implemented software components from capabilities that still require independent validation or further development.

## 11. Project Objective

The long-term objective is to develop a reliable, evidence-grounded, multimodal scientific discovery assistant that can retrieve relevant research, generate testable hypotheses, execute controlled experiments, evaluate results, and produce traceable research reports.

The project prioritizes transparent evidence handling, safe execution, reproducibility, and honest reporting of scientific limitations.

## Final Demonstration and Reproduction Instructions

Run the following from the repository root with a Python virtual environment activated and Docker running.

```powershell
python -m pip install -r requirements.txt
python -m pip install pytest
docker pull python:3.12-slim
```

Configure `GEMINI_API_KEY` in a local `.env` file. Never commit credentials.

Download Tox21:

```powershell
New-Item -ItemType Directory -Force data | Out-Null
Invoke-WebRequest -Uri "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz" -OutFile "data/tox21.csv.gz"
```

Launch the demonstrated Milvus and automatic-experiment configuration:

```powershell
$env:ASD_VECTOR_BACKEND = "milvus"
$env:ASD_AUTO_EXPERIMENTS = "1"
python -m streamlit run app.py
```

Example question: **What is molecule toxicity prediction?** The experiment is selected only when the matching verified publication and hypothesis are available. ChromaDB is the default when no backend is configured; automatic experiments are opt-in.

Reproduce the molecular study separately with `python -m scripts.train_toxicity_model`. The paper pilot evaluator (`python -m scripts.evaluate_paper_holdout`) requires a separately prepared local corpus at `data/paper_holdout_benchmark.json`. Its source DOIs are recorded in the manifest; complete abstracts are not distributed here.

Before regression testing, back up any important `research_results.json` export (tests can overwrite it).

```powershell
Remove-Item Env:ASD_AUTO_EXPERIMENTS -ErrorAction SilentlyContinue
Remove-Item Env:ASD_VECTOR_BACKEND -ErrorAction SilentlyContinue
python -m pytest tests -q --tb=short
python -m pip check
```

| Verified result | Value |
|---|---:|
| Automated tests | 285 passed |
| Subtests | 45 passed |
| Failures | 0 |
| Molecular AUROC | 0.6881 |
| Baseline AUROC | 0.5000 |
| Model average precision | 0.1437 |
| Training / holdout molecules | 5951 / 708 |
| Paper holdout pilot | 25% |

### Final reports and evidence

- [Architecture report](docs/final_architecture_report.md)
- [Simulated research paper (LaTeX)](docs/simulated_research_paper.tex)
- [Reproducibility manifest](docs/evidence/reproducibility_manifest.json)
- [Molecular experiment](docs/evidence/toxicity_experiment_results.json)
- [Automatic experiment](docs/evidence/autonomous_experiment_results.json)
- [Paper benchmark summary](docs/evidence/paper_benchmark_summary.json)

This is a demonstration-ready, bounded research prototype. Scheduled continuous ingestion, complete API cost tracking, broad autonomous experimentation, and stronger independent scientific evaluation remain future work. The paper holdout result is a small baseline, not proof of general research quality.
