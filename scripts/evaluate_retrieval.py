import csv
import re
from time import perf_counter
from statistics import mean
from src.retrieval.hybrid_retriever import setup_hybrid_retriever, CustomHybridRetriever

# Provisional relevance labels: exact dataset title + evidence phrase groups.
# Review retrieved text manually before treating these as gold labels.
UDHR = 'Universal Declaration of Human Rights'
CRC = 'Convention on the Rights of the Child'
CASES = [
    ('According to UDHR Article 26, what education must be free?', UDHR, [('education',), ('elementary',), ('free',)]),
    ('What does UDHR Article 3 protect?', UDHR, [('life',), ('liberty',), ('security',)]),
    ('What does UDHR say about freedom of religion?', UDHR, [('religion',), ('conscience',)]),
    ('What does UDHR say about equal pay?', UDHR, [('equal pay',), ('work',)]),
    ('What does the Convention on the Rights of the Child say about the best interests of the child?', CRC, [('best interests',), ('child',)]),
    ('What does the Convention on the Rights of the Child say about birth registration?', CRC, [('birth',), ('registered', 'registration'), ('name',)]),
    ('How does CEDAW define discrimination against women?', 'CEDAW', [('distinction',), ('exclusion',), ('restriction',)]),
    ('What does the International Covenant on Civil and Political Rights say about arbitrary arrest?', 'International Covenant on Civil and Political Rights', [('arbitrary arrest',), ('detention',)]),
]


def relevant(doc, title, groups):
    text = re.sub(r'\s+', ' ', doc.page_content.lower())
    return (doc.metadata.get('document_title', '').casefold() == title.casefold()
            and all(any(term in text for term in group) for group in groups))


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    retriever = CustomHybridRetriever(*setup_hybrid_retriever())
    configs = []
    for k in (3, 5, 10):
        for method in ('similarity', 'bm25', 'hybrid'):
            configs.append((method, k, {}))
        for threshold in (0.3, 0.5, 0.7):
            configs.append(('threshold', k, {'threshold': threshold}))
        for lam in (0.3, 0.5, 0.7):
            configs.append(('mmr', k, {'lambda_mult': lam}))
    # Warm up embedding inference before timing.
    retriever.invoke(CASES[0][0], method='similarity')
    details, summary, passages = [], [], []
    for method, k, options in configs:
        rows = []
        for query, title, groups in CASES:
            start = perf_counter()
            docs = retriever.invoke(query, k=k, method=method, **options)
            elapsed = (perf_counter() - start) * 1000
            flags = [int(relevant(doc, title, groups)) for doc in docs]
            rr = next((1 / rank for rank, flag in enumerate(flags, 1) if flag), 0)
            row = dict(method=method, k=k, settings=str(options), query=query,
                       returned=len(docs), relevant=sum(flags), precision_at_k=sum(flags)/k,
                       reciprocal_rank=rr, hit=int(any(flags)), latency_ms=round(elapsed, 2))
            rows.append(row)
            for rank, (doc, flag) in enumerate(zip(docs, flags), 1):
                passages.append(dict(method=method, k=k, settings=str(options), query=query,
                                     rank=rank, title=doc.metadata.get('document_title'),
                                     chunk_id=doc.metadata.get('chunk_id'), source=doc.metadata.get('source_url'),
                                     provisional_relevance=flag, text=doc.page_content))
        details.extend(rows)
        summary.append(dict(method=method, k=k, settings=str(options),
                            precision_at_k=mean(r['precision_at_k'] for r in rows),
                            mrr=mean(r['reciprocal_rank'] for r in rows),
                            hit_rate=mean(r['hit'] for r in rows),
                            mean_latency_ms=mean(r['latency_ms'] for r in rows),
                            mean_returned=mean(r['returned'] for r in rows)))
    summary.sort(key=lambda r: (-r['hit_rate'], -r['mrr'], -r['precision_at_k'], r['mean_latency_ms']))
    write_csv('retrieval_results.csv', details)
    write_csv('retrieval_summary.csv', summary)
    if passages:
        write_csv('retrieval_passages.csv', passages)
    print('Best configuration by provisional labels:', summary[0])
    print('Review retrieval_passages.csv before final recommendation.')

if __name__ == '__main__':
    main()
