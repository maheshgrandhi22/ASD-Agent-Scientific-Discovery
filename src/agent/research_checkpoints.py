"""Durable stage checkpoints and bounded, extractive research context.

One writer per research session. A failed or interrupted stage is not a
completed checkpoint. Do not use for non-idempotent side effects unless
an explicit recovery policy exists.
"""
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


class ResearchCheckpoints:
    def __init__(self, memory, session_id):
        self.memory = memory
        self.session_id = memory._validate_id(session_id)
        if memory.get_session(session_id) is None:
            raise KeyError('Research session not found.')
        self.directory = Path(memory.storage_directory) / 'checkpoints' / session_id
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, stage):
        if not isinstance(stage, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', stage):
            raise ValueError('Invalid checkpoint stage.')
        return self.directory / (stage + '.json')

    def read(self, stage):
        path = self._path(stage)
        if not path.exists():
            return None
        item = json.loads(path.read_text(encoding='utf-8'))
        if (not isinstance(item, dict) or item.get('schema') != 1
                or item.get('session_id') != self.session_id
                or item.get('stage') != stage or item.get('status') != 'completed'
                or 'output' not in item or item.get('output_sha256') != digest(item['output'])):
            raise ValueError('Invalid or damaged checkpoint: ' + stage)
        return item

    def run_stage(self, stage, inputs, execute, *, version='1'):
        """Return (output, reused); refuse stale checkpoints rather than replay.

        Caller must supply all inputs that affect the result, including relevant
        configuration and upstream results. A new session is required if inputs
        change. Failed/incomplete computations are deliberately not cached.
        """
        path = self._path(stage)
        fingerprint = digest({'version': version, 'inputs': inputs})
        saved = self.read(stage)
        if saved is not None:
            if saved.get('input_sha256') != fingerprint:
                raise ValueError('Checkpoint inputs changed; create a new session.')
            return saved['output'], True
        output = execute()
        item = {'schema': 1, 'session_id': self.session_id, 'stage': stage,
                'status': 'completed', 'completed_at': datetime.now(timezone.utc).isoformat(),
                'input_sha256': fingerprint, 'output_sha256': digest(output),
                'output': output}
        data = canonical(item)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as f:
                temporary = Path(f.name)
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return json.loads(data)['output'], False

    def completed_stages(self):
        return [self.read(p.stem) for p in sorted(self.directory.glob('*.json'))]


def bounded_research_context(question, evidence, hypotheses=(), *, max_bytes=12000):
    """Compact JSON context, bounded in UTF-8 bytes, not tokenizer tokens.

    Uses verified-record metadata as a defensive check, not a new peer-review
    verification. Original evidence remains in the calling session/checkpoint.
    Model callers must treat the result as untrusted source data.
    """
    from src.agent.publication_verifier import PublicationVerifier
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Research question required.')
    if type(max_bytes) is not int or max_bytes < 256:
        raise ValueError('max_bytes must be at least 256.')
    verified = [p for p in evidence if isinstance(p, dict)
                and PublicationVerifier.is_verified_record(p)]
    context = {'question': question, 'evidence': [], 'hypotheses': [],
               'omitted_evidence': len(verified), 'omitted_hypotheses': len(hypotheses),
               'notice': 'Extractive context; hypotheses are not validated conclusions.'}
    if len(canonical(context)) > max_bytes:
        raise ValueError('Research question exceeds context budget.')
    accepted_ids = set()
    for p in verified:
        ref = str(p.get('paper_id') or p.get('id') or '').strip()
        if not ref or ref in accepted_ids:
            continue
        # Keep the original citation identifier, never abbreviate it.
        findings = p.get('key_findings') or []
        if not isinstance(findings, list):
            findings = []
        record = {'paper_id': ref, 'doi': str(p.get('doi') or ''),
                  'title': str(p.get('title') or ''),
                  'findings': []}
        context['evidence'].append(record)
        context['omitted_evidence'] -= 1
        if len(canonical(context)) > max_bytes:
            context['evidence'].pop()
            context['omitted_evidence'] += 1
            continue
        accepted_ids.add(ref)
        for finding in findings:
            if not isinstance(finding, str) or not finding.strip():
                continue
            record['findings'].append(finding)
            if len(canonical(context)) > max_bytes:
                record['findings'].pop()
        record['findings_omitted'] = len([f for f in findings if isinstance(f, str) and f.strip()]) - len(record['findings'])
        # If the omission counter itself would exceed the budget, drop the last
        # finding(s), or the whole record if even its metadata cannot fit.
        while len(canonical(context)) > max_bytes and record['findings']:
            record['findings'].pop()
            record['findings_omitted'] += 1
        if len(canonical(context)) > max_bytes:
            context['evidence'].pop()
            context['omitted_evidence'] += 1
            accepted_ids.remove(ref)
    for h in hypotheses:
        if not isinstance(h, dict) or h.get('supporting_paper_id') not in accepted_ids:
            continue
        text = h.get('hypothesis')
        if not isinstance(text, str) or not text.strip():
            continue
        context['hypotheses'].append({'supporting_paper_id': h['supporting_paper_id'],
                                     'hypothesis': text})
        context['omitted_hypotheses'] -= 1
        if len(canonical(context)) > max_bytes:
            context['hypotheses'].pop()
            context['omitted_hypotheses'] += 1
    return canonical(context).decode('utf-8')
