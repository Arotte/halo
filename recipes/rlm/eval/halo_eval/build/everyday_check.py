"""Audit the shipped transfer set, or verify a downloaded original byte-for-byte."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from ..paths import everyday_dir

ROOT = everyday_dir()

def load_rows(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]

def digest(data):
    return hashlib.sha256(data).hexdigest()

def audit():
    docs = json.loads((ROOT / 'sources.json').read_text())
    prompts = load_rows('inputs.jsonl')
    labels = load_rows('gold.jsonl')
    assert len(docs) == len({d['id'] for d in docs}) == len({d['sha256'] for d in docs}) == 40
    assert len(prompts) == len({p['id'] for p in prompts}) == len({g['id'] for g in labels}) == 60
    assert {p['id'] for p in prompts} == {g['id'] for g in labels}
    inputs = {p['id']: p for p in prompts}
    texts = {}
    for doc in docs:
        source = (ROOT / doc['file']).read_bytes()
        assert digest(source) == doc['sha256'], doc['id']
        assert doc['license_url'] and doc['rights_evidence'] and doc['source_sha256']
        texts[doc['id']] = source.decode('utf-8')
    assert {doc['file'] for doc in docs} == {str(p.relative_to(ROOT)) for p in (ROOT / 'documents').glob('*.txt')}
    assert {p['document_id'] for p in prompts} == set(texts)
    for row in labels:
        prompt = inputs[row['id']]
        text = texts[row['document_id']]
        assert row['document_id'] == prompt['document_id']
        assert 'verdict' not in prompt and 'evidence' not in prompt
        assert prompt['document_path'] == 'documents/' + row['document_id'] + '.txt'
        assert row['verdict'] in {'yes', 'no', 'not_in_contract'}
        assert (row['verdict'] == 'not_in_contract') == (row['evidence'] == [])
        for span in row['evidence']:
            assert 0 <= span['start'] < span['end'] <= len(text)
            assert text[span['start']:span['end']] == span['text']
            assert len(' '.join(span['text'].split())) <= 400
    return {'documents': len(docs), 'category_counts': dict(Counter(d['category'] for d in docs)),
            'questions': len(labels), 'verdict_counts': dict(Counter(g['verdict'] for g in labels))}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', nargs=2, metavar=('DOCUMENT_ID', 'DOWNLOADED_FILE'),
                        help='verify publisher file bytes against sources.json')
    args = parser.parse_args()
    if args.original:
        key, path = args.original
        doc = next(d for d in json.loads((ROOT / 'sources.json').read_text()) if d['id'] == key)
        if digest(Path(path).read_bytes()) != doc['source_sha256']:
            raise SystemExit('Original file differs from the collected publisher snapshot.')
        print('Verified original:', key)
    print(json.dumps(audit(), indent=2))
