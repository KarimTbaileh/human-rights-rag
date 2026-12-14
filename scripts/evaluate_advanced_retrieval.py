import argparse
from pathlib import Path
from datetime import datetime
from statistics import mean
from time import perf_counter

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from src.ingestion.chunk_documents import chunk_human_rights_documents
from src.ingestion.clean_and_enrich import process_cleaning_pipeline
from src.retrieval.hybrid_retriever import CustomHybridRetriever, setup_hybrid_retriever, tokenize
from scripts.evaluate_retrieval import CASES, relevant, write_csv
from src.retrieval.reranker import setup_neural_reranker


def evaluate(retriever, model, config, details, passages):
    # Warm up both models outside the measured queries.
    query = CASES[0][0]
    warm = retriever.invoke(query, k=10, method='hybrid')
    if not warm:
        raise RuntimeError('No chunks retrieved during warm-up')
    model.predict([[query, doc.page_content] for doc in warm])
    for query, title, groups in CASES:
        start = perf_counter()
        candidates = retriever.invoke(query, k=10, method='hybrid')
        retrieval_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        scores = model.predict([[query, d.page_content] for d in candidates]) if candidates else []
        ranked = sorted(zip(candidates, scores), key=lambda pair: float(pair[1]), reverse=True)
        rerank_ms = (perf_counter() - start) * 1000
        for stage, k, docs, latency in [
            ('before_rerank', 10, candidates, retrieval_ms),
            ('before_rerank', 3, candidates[:3], retrieval_ms),
            ('after_rerank', 10, [d for d, s in ranked], retrieval_ms + rerank_ms),
            ('after_rerank', 3, [d for d, s in ranked[:3]], retrieval_ms + rerank_ms),
        ]:
            flags = [int(relevant(d, title, groups)) for d in docs]
            row = dict(**config, stage=stage, k=k, query=query, returned=len(docs),
                       precision_at_k=sum(flags)/k, reciprocal_rank=next((1/i for i,f in enumerate(flags,1) if f),0),
                       hit=int(any(flags)), latency_ms=latency, retrieval_ms=retrieval_ms,
                       rerank_ms=rerank_ms if stage == 'after_rerank' else 0)
            details.append(row)
            for rank, (doc, flag) in enumerate(zip(docs, flags), 1):
                passages.append(dict(**config, stage=stage, k=k, query=query, rank=rank,
                                     title=doc.metadata.get('document_title'), chunk_id=doc.metadata.get('chunk_id'),
                                     source=doc.metadata.get('source_url'), provisional_relevance=flag, text=doc.page_content))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['rerank','chunks','all'], default='all')
    args = parser.parse_args()
    output = Path('advanced_retrieval_runs') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True)
    model = setup_neural_reranker()
    details, passages = [], []
    if args.mode in ('rerank','all'):
        retriever = CustomHybridRetriever(*setup_hybrid_retriever())
        evaluate(retriever, model, dict(index='existing', chunk_size=1000, chunk_overlap=200), details, passages)
    if args.mode in ('chunks','all'):
        # Download/clean once: all new indexes use the same document snapshot.
        docs = [d for d in process_cleaning_pipeline('human_rights_links-2.csv') if d.page_content.strip()]
        if not docs:
            raise RuntimeError('No cleaned documents available')
        write_csv(output/'corpus_manifest.csv', [dict(source=d.metadata.get('source_url'), title=d.metadata.get('document_title'), characters=len(d.page_content)) for d in docs])
        embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
        for size, overlap in [(500,100),(1000,200),(1500,300),(1000,100),(1000,300)]:
            print(f'Experiment: chunk_size={size}, overlap={overlap}')
            chunks = chunk_human_rights_documents(docs, chunk_size=size, chunk_overlap=overlap)
            if not chunks:
                raise RuntimeError('No chunks created')
            store = Chroma.from_documents(chunks, embeddings, persist_directory=str(output/f'chroma_{size}_{overlap}'))
            bm25 = BM25Retriever.from_documents(chunks, preprocess_func=tokenize)
            retriever = CustomHybridRetriever(bm25, store.as_retriever(search_kwargs={'k':10}))
            evaluate(retriever, model, dict(index='rebuilt',chunk_size=size,chunk_overlap=overlap), details, passages)
    summary = []
    keys = ('index','chunk_size','chunk_overlap','stage','k')
    for key in dict.fromkeys(tuple(r[k] for k in keys) for r in details):
        rows = [r for r in details if tuple(r[k] for k in keys)==key]
        summary.append(dict(zip(keys,key), questions=len(rows), precision_at_k=mean(r['precision_at_k'] for r in rows),
                            mrr=mean(r['reciprocal_rank'] for r in rows), hit_rate=mean(r['hit'] for r in rows),
                            mean_latency_ms=mean(r['latency_ms'] for r in rows),mean_rerank_ms=mean(r['rerank_ms'] for r in rows)))
    write_csv(output/'advanced_results.csv',details)
    write_csv(output/'advanced_summary.csv',summary)
    if passages:
        write_csv(output/'advanced_passages.csv',passages)
    print(f'\nResults saved to {output}')
    for row in summary:
        if row['k']==3:
            print(row)

if __name__ == '__main__':
    main()
