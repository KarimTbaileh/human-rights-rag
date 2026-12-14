"""Supplementary, retrieval-only check (Task 3): do the five configurations rank the gold
passages the same way on the HELD-OUT questions as on the dev questions?

Why: the pre-declared rule kept the baseline (A) on dev, so the full end-to-end held-out run
was done for A only. Generating and judging B-E on held-out as well would need about 36 extra
answers and about 150 judge calls on a machine that had already run out of memory. Retrieval is
deterministic and needs no LLM, so this cheap check tests whether the retrieval side of the
decision generalises. It does NOT replace an end-to-end evaluation of B-E on held-out.

Uses the application's own retrieve_passages() and only reads ChromaDB.
Output: evaluation/results/held_out_retrieval_check.csv

    python evaluation/held_out_retrieval_check.py
"""
import os
import sys
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'          # use the cached embedding model, no network
os.environ['ANONYMIZED_TELEMETRY'] = 'False'
ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
os.chdir(ROOT)  # ChromaDB needs the relative './chroma_db' path (non-ASCII folder name)
sys.path[:0] = [str(ROOT), str(EVAL_DIR)]

import evaluation_metrics as em                                  # noqa: E402
from evaluate_application import CONFIGS, load_cases, write_csv  # noqa: E402
from src.retrieval.hybrid_retriever import CustomHybridRetriever, setup_hybrid_retriever  # noqa: E402
from src.generation.rag_chain import retrieve_passages                          # noqa: E402


def main():
    bm25, vector_retriever = setup_hybrid_retriever()
    retriever = CustomHybridRetriever(bm25, vector_retriever)
    rows = []
    for split in ('dev', 'held_out'):
        cases = [c for c in load_cases(split) if c['expected_chunk_ids']]  # skip unanswerable
        for name, settings in CONFIGS.values():
            hits, rr, precision, ranks = [], [], [], []
            for case in cases:
                docs, _ = retrieve_passages(case['question'], retriever, settings)
                flags = em.relevance_flags([d.metadata.get('chunk_id') for d in docs], case['expected_chunk_ids'])
                hits.append(em.hit_at_k(flags, settings.top_k))
                rr.append(em.reciprocal_rank(flags))
                precision.append(em.precision_at_k(flags, settings.top_k))
                first = next((i for i, f in enumerate(flags, 1) if f), '-')
                ranks.append(f"{case['id']}:{first}")
            rows.append(dict(split=split, config=name, top_k=settings.top_k, fetch_k=settings.fetch_k,
                             questions_with_gold=len(cases), hit_at_k=em.nanmean(hits), mrr=em.nanmean(rr),
                             precision_at_k=em.nanmean(precision), first_gold_rank=' '.join(ranks)))
            print(f"{split:8} {name:24} hit={rows[-1]['hit_at_k']:.3f} mrr={rows[-1]['mrr']:.3f}  {' '.join(ranks)}")
    write_csv(EVAL_DIR / 'results' / 'held_out_retrieval_check.csv', rows)


if __name__ == '__main__':
    main()
