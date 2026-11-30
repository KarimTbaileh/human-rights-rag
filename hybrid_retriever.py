from collections import defaultdict
import re
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document


def tokenize(text):
    return re.findall(r'\w+', text.lower())


def setup_hybrid_retriever(persist_directory='./chroma_db', csv_file='human_rights_links-2.csv'):
    embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
    store = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    data = store.get(include=['documents', 'metadatas'])
    if not data['ids']:
        raise RuntimeError('Empty Chroma database. Run python vector_store.py first.')
    chunks = [Document(page_content=t, metadata=m or {})
              for t, m in zip(data['documents'], data['metadatas']) if t]
    bm25 = BM25Retriever.from_documents(chunks, preprocess_func=tokenize)
    bm25.k = 10
    return bm25, store.as_retriever(search_kwargs={'k': 10})


def chunk_key(doc):
    return (doc.metadata.get('source_url', ''), doc.metadata.get('chunk_id', ''), doc.page_content)


class CustomHybridRetriever:
    def __init__(self, bm25, vector_retriever):
        self.bm25 = bm25
        self.vector = vector_retriever
        self.store = vector_retriever.vectorstore

    def keyword_search(self, query, k):
        # Use the same indexed chunks and tokenization as BM25Retriever.
        return self.bm25.vectorizer.get_top_n(tokenize(query), self.bm25.docs, n=k)

    def invoke(self, query, k=3, method='hybrid', threshold=0.5, lambda_mult=0.5, fetch_k=30):
        if k < 1:
            raise ValueError('k must be positive')
        if method == 'similarity':
            return self.store.similarity_search(query, k=k)
        if method == 'mmr':
            return self.store.max_marginal_relevance_search(query, k=k, fetch_k=max(k, fetch_k), lambda_mult=lambda_mult)
        if method == 'threshold':
            return self.store.as_retriever(search_type='similarity_score_threshold', search_kwargs={'k': k, 'score_threshold': threshold}).invoke(query)
        if method == 'bm25':
            return self.keyword_search(query, k)
        if method != 'hybrid':
            raise ValueError(f'Unknown retrieval method: {method}')
        depth = max(k, fetch_k)
        rankings = [self.store.similarity_search(query, k=depth), self.keyword_search(query, depth)]
        scores = defaultdict(float)
        documents = {}
        for ranking in rankings:
            seen = set()
            for rank, doc in enumerate(ranking, 1):
                key = chunk_key(doc)
                if key in seen:
                    continue
                seen.add(key)
                documents[key] = doc
                scores[key] += 1 / (60 + rank)
        return [documents[key] for key in sorted(scores, key=scores.get, reverse=True)[:k]]
