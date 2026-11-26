"""Prepare a frozen PubMed holdout cohort without writing to the evidence store."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data/paper_holdout_benchmark.json"
MANIFEST = ROOT / "data/expanded_paper_holdout.json"
QUERY = ('("molecular toxicity"[Title/Abstract] OR "chemical toxicity"[Title/Abstract] '
         'OR "compound toxicity"[Title/Abstract] OR "toxicological endpoints"[Title/Abstract] '
         'OR "toxicity prediction"[Title/Abstract]) AND '
         '("machine learning"[Title/Abstract] OR "deep learning"[Title/Abstract] '
         'OR QSAR[Title/Abstract]) AND (2025/01/01[Date - Publication] : 2026/11/26[Date - Publication]) '
         'AND "Journal Article"[Publication Type] NOT "Review"[Publication Type]')


def doi_key(value):
    value = str(value or '').strip().casefold()
    return re.sub(r'^(https?://(dx\.)?doi\.org/|doi:\s*)', '', value)


def title_key(value):
    return ' '.join(str(value or '').casefold().split())


def select(papers, excluded, target):
    if type(target) is not int or target < 1:
        raise ValueError('Positive target required.')
    seen_doi = {doi_key(p.get('doi')) for p in excluded}
    seen_title = {title_key(p.get('title')) for p in excluded}
    seen_id = {str(p.get('id') or p.get('pmid') or '') for p in excluded}
    chosen = []
    for p in papers:
        doi, title = doi_key(p.get('doi')), title_key(p.get('title'))
        pid = str(p.get('id') or p.get('pmid') or '')
        abstract = str(p.get('abstract') or p.get('summary') or '').strip()
        authors = p.get('authors') or []
        types = {str(t).casefold() for t in p.get('publication_types', [])}
        year = re.match(r'^\s*(2025|2026)\b', str(p.get('published', '')))
        text = (title+' '+abstract).casefold()
        if not (doi.startswith('10.') and '/' in doi and title and pid and year
                and len(abstract) >= 200 and isinstance(authors, list)
                and any(isinstance(a, str) and a.strip() for a in authors)
                and 'journal article' in types and not types.intersection({'review', 'systematic review', 'meta-analysis', 'retracted publication', 'retraction of publication', 'preprint', 'editorial', 'letter'})
                and 'toxic' in text and any(x in text for x in ('machine learning','deep learning','qsar','predict'))):
            continue
        if doi in seen_doi or title in seen_title or pid in seen_id:
            continue
        seen_doi.add(doi); seen_title.add(title); seen_id.add(pid)
        chosen.append({**p, 'doi': doi, 'abstract': abstract,
                       'authorship_status': 'named author metadata; independent human authorship not established',
                       'peer_review_status': 'not independently verified for holdout reference'})
        if len(chosen) == target:
            break
    return chosen


def freeze(pilot, candidates, target):
    support = pilot['support_papers']
    if not support or not all(doi_key(p.get('doi')) for p in support):
        raise ValueError('Existing support DOI(s) required.')
    if 'toxic' not in str(pilot['research_question']).casefold():
        raise ValueError('Existing pilot question is outside this cohort scope.')
    selected = select(candidates, support + pilot['holdout_papers'], target)
    if len(selected) != target:
        raise ValueError(f'Only {len(selected)} eligible papers of {target}; no cohort frozen.')
    return {'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
            'research_question': pilot['research_question'], 'support_papers': support,
            'holdout_papers': selected, 'selection_query': QUERY,
            'candidate_count': len(candidates), 'target_count': target,
            'selection_method': 'First eligible PubMed recent-first records, no score-based selection; original pilot references excluded.',
            'scope': 'One molecular-toxicity research question; three rubric dimensions per paper.',
            'authorship_limit': 'PubMed author metadata only; independent human authorship and peer review of holdout references not established.'}


def validate(manifest):
    support, holdout = manifest['support_papers'], manifest['holdout_papers']
    a = [doi_key(p.get('doi')) for p in support]
    b = [doi_key(p.get('doi')) for p in holdout]
    ta = {title_key(p.get('title')) for p in support}
    tb = [title_key(p.get('title')) for p in holdout]
    if (not a or not b or '' in a+b or set(a)&set(b) or len(set(b)) != len(b)
            or not all(tb) or ta&set(tb) or len(set(tb))!=len(tb)
            or len(b)!=manifest['target_count']):
        raise ValueError('Invalid or overlapping frozen cohort.')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=int, default=10)
    args = parser.parse_args()
    if MANIFEST.exists():
        raise SystemExit('Frozen cohort already exists. Not replacing it.')
    if not 1 <= args.target <= 20:
        raise SystemExit('Choose a target from 1 to 20.')
    from src.agent.pubmed_retriever import PubMedRetriever
    pilot = json.loads(PILOT.read_text(encoding='utf-8-sig'))
    candidates = PubMedRetriever().search('molecular toxicity prediction', max_results=80,
                                          search_expression=QUERY, recent=True)
    manifest = validate(freeze(pilot, candidates, args.target))
    with MANIFEST.open('x', encoding='utf-8') as out:
        json.dump(manifest, out, indent=2, ensure_ascii=False)
    print('Frozen cohort SHA256:', hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
    print('Candidate count:', len(candidates), 'Holdout count:', len(manifest['holdout_papers']))
    for p in manifest['holdout_papers']:
        print(p['published'], p['doi'], p['title'], p.get('url', ''))
    print(manifest['authorship_limit'])
    print('Review titles, dates and author records before running the evaluator.')

if __name__ == '__main__':
    main()
