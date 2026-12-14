"""Exploratory, retrieval-only experiment (Task 3): does indexing the document title
in BM25 (F1) or expanding treaty acronyms in the query (F2) recover gold passages
that the baseline hybrid retriever misses (e.g. 'UDHR Article 3')?

No LLM calls, ChromaDB is only read. Dev results decide; held-out is reported for
information. Output: evaluation/results/exploratory_title_bm25.csv

    python evaluation/explore_title_bm25.py
"""
import csv
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['ANONYMIZED_TELEMETRY'] = 'False'
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # ChromaDB needs the relative './chroma_db' path (non-ASCII folder name)
import sys
sys.path.insert(0, str(ROOT))
import json
import re
from collections import defaultdict
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from src.retrieval.hybrid_retriever import setup_hybrid_retriever, CustomHybridRetriever, tokenize, chunk_key
ACR={'UDHR':'Universal Declaration of Human Rights','ICCPR':'International Covenant on Civil and Political Rights',
     'ICESCR':'International Covenant on Economic Social and Cultural Rights','CRC':'Convention on the Rights of the Child',
     'CEDAW':'Convention on the Elimination of All Forms of Discrimination against Women',
     'CAT':'Convention against Torture'}
def expand(q):
    for a,f in ACR.items():
        if re.search(rf'\b{a}\b',q) and f.lower() not in q.lower(): q=q+f' ({f})'
    return q
ds=json.load(open('evaluation/evaluation_dataset.json',encoding='utf-8'))['cases']
bm25,vec=setup_hybrid_retriever(); base=CustomHybridRetriever(bm25,vec)
orig=bm25.docs
aug=[Document(page_content=(d.metadata.get('document_title','')+'\n'+d.page_content),metadata=d.metadata) for d in orig]
bm_aug=BM25Retriever.from_documents(aug,preprocess_func=tokenize); back={id(a):o for a,o in zip(bm_aug.docs,orig)}
def hybrid(q,k=10,depth=30,title=False):
    dense=base.store.similarity_search(q,k=depth)
    if title: kw=[back[id(d)] for d in bm_aug.vectorizer.get_top_n(tokenize(q),bm_aug.docs,n=depth)]
    else: kw=base.keyword_search(q,depth)
    s=defaultdict(float); docs={}
    for ranking in (dense,kw):
        for r,d in enumerate(ranking,1):
            key=chunk_key(d); docs[key]=d; s[key]+=1/(60+r)
    return [docs[x] for x in sorted(s,key=s.get,reverse=True)[:k]]
variants={'A_base':lambda q:hybrid(q),'F1_titleBM25':lambda q:hybrid(q,title=True),'F2_title+acronym':lambda q:hybrid(expand(q),title=True)}
rows=[]
for name,f in variants.items():
    for split in ('dev','held_out'):
        hits=[];rr=[];detail=[]
        for c in ds:
            if c['split']!=split or not c['expected_chunk_ids']: continue
            ids=[d.metadata['chunk_id'] for d in f(c['question'])]
            rk=[i for i,x in enumerate(ids,1) if x in c['expected_chunk_ids']]
            hits.append(bool(rk)); rr.append(1/rk[0] if rk else 0); detail.append(f"{c['id'][3:]}:{rk[0] if rk else '-'}")
        print(f"{name:18} {split:8} hit={sum(hits)}/{len(hits)} mrr={sum(rr)/len(rr):.3f}  {' '.join(detail)}")
        rows.append(dict(variant=name, split=split, questions_with_gold=len(hits), hit_at_10=sum(hits)/len(hits),
                         mrr=sum(rr)/len(rr), first_gold_rank_per_question=' '.join(detail)))
assert hybrid(ds[0]['question'])==base.invoke(ds[0]['question'],k=10,method='hybrid'), 'reimplementation differs from project retriever'
print('baseline reimplementation matches project retriever')

with open('evaluation/results/exploratory_title_bm25.csv','w',newline='',encoding='utf-8-sig') as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('saved evaluation/results/exploratory_title_bm25.csv')
