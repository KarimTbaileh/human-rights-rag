"""Verify the Task 3 evaluation dataset against the real ChromaDB corpus.

What it does (read-only on ChromaDB):
1. Checks that every `reference_evidence` quote appears verbatim (whitespace and
   case normalised) in at least one chunk of an expected document.
2. Builds the chunk-level relevance labels (`expected_chunk_ids`) from the
   `evidence_rules` (title + phrase) and writes them back into the dataset.

Run from the project root:
    python evaluation/verify_dataset.py
"""
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parents[1]
# ChromaDB's Rust HNSW loader fails on absolute paths containing non-ASCII
# characters (this project lives under an Arabic folder name), so always work
# from the project root and use the relative path './chroma_db', like the app.
os.chdir(ROOT)
DATASET = Path(__file__).with_name('evaluation_dataset.json')


def normalise(text):
    """Lower-case, unify quotes and collapse whitespace so line breaks do not matter."""
    text = text.replace('“', '"').replace('”', '"').replace('’', "'")
    return re.sub(r'\s+', ' ', text).strip().lower()


def load_chunks(persist_directory='./chroma_db'):
    client = chromadb.PersistentClient(path=str(persist_directory))
    data = client.get_collection('langchain').get(include=['documents', 'metadatas'])
    return [dict(chunk_id=m.get('chunk_id'), title=m.get('document_title', ''),
                 url=m.get('source_url', ''), text=normalise(t or ''))
            for t, m in zip(data['documents'], data['metadatas'])]


def relevant_chunk_ids(case, chunks):
    """Chunks that belong to an evidence title AND contain its evidence phrase."""
    ids = []
    for rule in case['evidence_rules']:
        phrase = normalise(rule['phrase'])
        ids += [c['chunk_id'] for c in chunks if c['title'] == rule['title'] and phrase in c['text']]
    return sorted(set(ids))


def main():
    dataset = json.loads(DATASET.read_text(encoding='utf-8'))
    chunks = load_chunks()
    print(f'Loaded {len(chunks)} chunks from ChromaDB')
    problems = 0
    for case in dataset['cases']:
        # 1. Every quote must exist in an expected document.
        for quote in case['reference_evidence']:
            q = normalise(quote)
            hits = [c['chunk_id'] for c in chunks if c['title'] in case['expected_documents'] and q in c['text']]
            if not hits:
                problems += 1
                print(f'  [MISSING QUOTE] {case["id"]}: {quote[:80]}...')
        # 2. Relevance labels from the evidence rules.
        ids = relevant_chunk_ids(case, chunks)
        if case['expected_answerability'] != 'unanswerable' and not ids:
            problems += 1
            print(f'  [NO RELEVANT CHUNK] {case["id"]}')
        if case['expected_answerability'] == 'unanswerable' and ids:
            problems += 1
            print(f'  [UNEXPECTED EVIDENCE] {case["id"]}: {ids}')
        case['expected_chunk_ids'] = ids
        print(f'{case["id"]:6} {case["split"]:9} {case["category"]:24} {case["expected_answerability"]:13} {ids}')
    print('\nSplit x category:', dict(Counter((c['split'], c['category']) for c in dataset['cases'])))
    if problems:
        print(f'\n{problems} problem(s) found; dataset NOT updated.')
        sys.exit(1)
    DATASET.write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('\nAll quotes verified. expected_chunk_ids written to', DATASET.name)


if __name__ == '__main__':
    main()
