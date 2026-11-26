from scripts.prepare_expanded_paper_holdout import select, freeze, validate
import pytest


def paper(i, **kw):
    return {"id": f"PMID:{i}", "doi": f"10.1234/{i}", "title": f"Toxicity prediction study {i}",
            "abstract": "Machine learning for chemical toxicity prediction. " * 8,
            "authors": ["Example Author"], "published": "2025",
            "publication_types": ["Journal Article"], **kw}


def test_recent_eligible_dedup_and_old_pilot_exclusion():
    p = paper(1)
    chosen = select([p, paper(2, doi="https://doi.org/10.1234/1"), paper(3, published="2024"),
                     paper(4, authors=[]), paper(5, publication_types=["Review"]), paper(6), paper(7)], [paper(6)], 10)
    assert [x['doi'] for x in chosen] == ['10.1234/1', '10.1234/7']
    assert chosen[0]['peer_review_status'].startswith('not independently')


def test_freeze_rejects_short_cohort():
    pilot = {"research_question": "Molecular toxicity prediction", "support_papers": [paper(1)], "holdout_papers": [paper(2)]}
    with pytest.raises(ValueError, match='Only 1 eligible'):
        freeze(pilot, [paper(1),paper(2),paper(3)], 2)


def test_validate_rejects_overlap():
    pilot = {"research_question": "Molecular toxicity prediction", "support_papers": [paper(1)], "holdout_papers": [paper(2)]}
    manifest = freeze(pilot, [paper(3),paper(4)], 2)
    assert validate(manifest) is manifest
    manifest['holdout_papers'][0]['doi'] = 'https://doi.org/10.1234/1'
    with pytest.raises(ValueError):
        validate(manifest)
