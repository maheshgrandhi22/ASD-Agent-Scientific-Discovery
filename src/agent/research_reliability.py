"""Deduplicate already-verified evidence and describe workflow outcomes."""
import re
from urllib.parse import unquote


def doi_key(paper):
    for field in ("doi", "verified_identifier", "id", "url"):
        value = paper.get(field)
        if not isinstance(value, str):
            continue
        key = unquote(value.strip()).casefold()
        key = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", key)
        if re.fullmatch(r"10\.\d{4,9}/\S+", key):
            return key
    return ""


def unique_publications(papers):
    """Use DOI when available, otherwise exact stable ID; never merge metadata.

    Call only after authoritative verification. Preserve the first record and
    its citation identity. Different known DOIs are not merged by title.
    """
    seen = set()
    output = []
    for paper in papers:
        doi = doi_key(paper)
        identity = str(paper.get("id") or paper.get("paper_id") or "").strip()
        key = ("doi", doi) if doi else (("id", identity) if identity else None)
        if key is not None and key in seen:
            continue
        if key is not None:
            seen.add(key)
        output.append(paper)
    return output


def workflow_outcome(execution, experiment):
    if execution.get("status") != "success":
        return "incomplete"
    if experiment.get("status") not in {
        "completed", "disabled", "no_supported_experiment",
        "skipped_insufficient_evidence", "skipped_no_matching_hypothesis",
    }:
        return "incomplete"
    return "completed"
