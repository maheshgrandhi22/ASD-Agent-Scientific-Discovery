"""Periodic, fail-closed literature ingestion using the existing verified store."""
import argparse
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import time

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "data" / "literature_ingestion_status.json"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def identity(paper):
    doi = str(paper.get("doi") or "").strip().casefold()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.startswith(prefix):
            doi = doi[len(prefix):].strip()
            break
    return "doi:" + doi if doi else "id:" + str(paper.get("id") or "")


def run_cycle(sources, store, queries, limit=10, sleep=time.sleep):
    """Return counts of fetched, rejected, duplicate and upserted records.

    Upserts are not counts of newly inserted records. Duplicate DOI detection
    applies within a cycle; the store's existing IDs handle repeated upserts.
    """
    report = {"started_at": utc_now(), "status": "running", "queries": list(queries),
              "sources": {}, "errors": []}
    seen = set()
    for name, retriever in sources.items():
        counts = dict(fetched=0, upserted=0, rejected=0, duplicates=0, errors=0, successful_searches=0)
        report["sources"][name] = counts
        for query in queries:
            for attempt in range(2):
                try:
                    papers = retriever.search(query, max_results=limit, recent=True)
                    counts["successful_searches"] += 1
                    break
                except Exception as exc:
                    if attempt == 0:
                        sleep(4)
                    else:
                        counts["errors"] += 1
                        report["errors"].append(f"{name} search: {type(exc).__name__}: {exc}")
                        papers = []
            counts["fetched"] += len(papers)
            for paper in papers:
                paper = dict(paper)
                paper.setdefault("source", name)
                if name == "arXiv":
                    paper.setdefault("url", paper.get("id", ""))
                key = identity(paper)
                if key in seen:
                    counts["duplicates"] += 1
                    continue
                try:
                    # Never write directly to the collection or trust flags.
                    n = store.add_papers([paper])
                    counts["upserted"] += n
                    if n:
                        seen.add(key)
                except ValueError as exc:
                    if "Publication provider verification failed" in str(exc):
                        counts["rejected"] += 1
                    else:
                        counts["errors"] += 1
                        report["errors"].append(f"{name} store: {type(exc).__name__}: {exc}")
                except Exception as exc:
                    counts["errors"] += 1
                    report["errors"].append(f"{name} store: {type(exc).__name__}: {exc}")
    report["finished_at"] = utc_now()
    report["status"] = ("partial" if report["errors"] else "completed") if any(
        x["successful_searches"] for x in report["sources"].values()) else "failed"
    return report


def write_status(report, path=STATUS):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    with path.with_name("literature_ingestion_history.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(report) + "\n")


def live_cycle(queries, limit):
    started = utc_now()
    store = None
    try:
        from src.agent.literature_retriever import LiteratureRetriever
        from src.agent.pubmed_retriever import PubMedRetriever
        from src.agent.milvus_vector_store import MilvusScientificVectorStore
        from src.agent.publication_verifier import PublicationVerifier
        from src.agent.crossref_peer_review_provider import CrossrefPeerReviewProvider
        verifier = PublicationVerifier(provider=CrossrefPeerReviewProvider(),
                                       provider_name=CrossrefPeerReviewProvider.PROVIDER_NAME)
        store = MilvusScientificVectorStore(database_path=str(ROOT / "data" / "scientific_milvus.db"),
                                            publication_verifier=verifier)
        report = run_cycle({"arXiv": LiteratureRetriever(), "PubMed": PubMedRetriever()},
                           store, queries, limit)
    except Exception as exc:
        report = {"started_at": started, "finished_at": utc_now(), "status": "failed",
                  "queries": queries, "sources": {}, "errors": [f"{type(exc).__name__}: {exc}"]}
    finally:
        if store is not None:
            try:
                store.close()
            except Exception as exc:
                report["status"] = "partial" if report["status"] == "completed" else report["status"]
                report["errors"].append(f"Close failed: {type(exc).__name__}: {exc}")
    write_status(report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", action="append", help="Repeat to monitor multiple topics")
    parser.add_argument("--max-results", type=int, default=10)
    parser.add_argument("--interval-minutes", type=int, default=0,
                        help="0 = run once; positive = repeat while process is running")
    args = parser.parse_args()
    if not 1 <= args.max_results <= 100 or args.interval_minutes < 0:
        parser.error("max-results must be 1..100 and interval non-negative")
    queries = args.query or ["molecular toxicity"]
    if any(not q.strip() for q in queries):
        parser.error("queries must not be empty")
    while True:
        report = live_cycle(queries, args.max_results)
        if args.interval_minutes == 0:
            return 0 if report["status"] == "completed" else 1
        time.sleep(args.interval_minutes * 60)


if __name__ == "__main__":
    raise SystemExit(main())
