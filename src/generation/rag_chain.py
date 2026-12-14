"""The application pipeline: hybrid retrieval -> strict JSON prompt -> local Ollama answer.

Shared by the Streamlit app (app_pages/chat.py) and the Task 3 evaluation
(evaluation/evaluate_application.py imports retrieve_passages and generate_answer).
"""
from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from time import perf_counter
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from src.core.rag_config import ABSTENTION_MESSAGE, DEFAULT_SETTINGS, RAGSettings
from src.generation.prompt_strategies import (  # format_docs: re-exported for evaluate_rag.py
    CITING_STRATEGIES,
    CONTEXT_FORMAT_LABELS,
    STRATEGY_LABELS,
    build_prompt,
    format_docs,
    source_records,
)
from src.retrieval.hybrid_retriever import RETRIEVAL_LABELS, CustomHybridRetriever, load_hybrid_retriever

logger = logging.getLogger(__name__)


def setup_rag_chain(model_name: str | None = None,
                    settings: RAGSettings = DEFAULT_SETTINGS) -> tuple[ChatOllama, ChatPromptTemplate]:
    """Create the local Ollama chat model and the selected prompt (strict_json by default)."""
    model_name = model_name or settings.model_name
    logger.info('Initializing local Ollama LLM with model: %s', model_name)
    llm = ChatOllama(
        model=model_name,
        temperature=settings.temperature,
        seed=settings.seed,
        num_ctx=settings.num_ctx,
        num_predict=settings.num_predict,
    )
    return llm, build_prompt(settings.prompt_strategy)


def build_pipeline(settings: RAGSettings = DEFAULT_SETTINGS) -> tuple[CustomHybridRetriever, ChatOllama,
                                                                     ChatPromptTemplate]:
    """Load everything run_rag_query() needs: (retriever, llm, prompt). Loads MiniLM and opens Chroma.

    Raises ValueError for rerank=True: reranking is an offline experiment (reranker.py) and is not
    part of this pipeline, so accepting the flag would silently ignore it.
    """
    if settings.rerank:
        raise ValueError('rerank=True is not supported by the application pipeline (see reranker.py).')
    retriever = load_hybrid_retriever(settings)
    llm, prompt = setup_rag_chain(settings=settings)
    return retriever, llm, prompt


def describe_settings(settings: RAGSettings = DEFAULT_SETTINGS) -> dict[str, str]:
    """Human-readable labels of the active configuration, for the app's sidebar."""
    method = settings.retrieval_method
    depth = f' (candidate depth {settings.fetch_k})' if method in ('hybrid', 'mmr') else ''
    strategy = settings.prompt_strategy
    return dict(
        retrieval=RETRIEVAL_LABELS.get(method, method),
        fusion='RRF' if method == 'hybrid' else 'None',
        top_k=f'{settings.top_k}{depth}',
        reranking='Enabled' if settings.rerank else 'Disabled',
        prompt_strategy=STRATEGY_LABELS.get(strategy, strategy),
        citations='Enabled' if strategy in CITING_STRATEGIES else 'Not requested by the prompt',
        context_format=CONTEXT_FORMAT_LABELS.get(strategy, strategy),
        llm=f'Ollama ({settings.model_name})',
    )


def extract_citations(answer: str | None) -> list[str]:
    """Return the source IDs cited in an answer, e.g. '[S1]' or '[S1, S3]' -> ['S1', 'S3']."""
    ids = []
    for group in re.findall(r'\[([^\]]*)\]', answer or ''):
        ids += re.findall(r'\bS\d+\b', group)
    return sorted(set(ids), key=lambda s: int(s[1:]))


def retrieve_passages(question: str, retriever: CustomHybridRetriever,
                      settings: RAGSettings = DEFAULT_SETTINGS) -> tuple[list[Document], float]:
    """Step 1 of the pipeline: hybrid retrieval. Returns (docs, latency in ms)."""
    start = perf_counter()
    docs = retriever.invoke(question, k=settings.top_k, method=settings.retrieval_method, fetch_k=settings.fetch_k)
    return docs, (perf_counter() - start) * 1000


def generate_answer(question: str, docs: Sequence[Document], llm: Any, prompt: ChatPromptTemplate,
                    settings: RAGSettings = DEFAULT_SETTINGS) -> dict[str, Any]:
    """Step 2 of the pipeline: strict JSON prompt + Ollama generation.

    With no retrieved passages the fixed abstention message is returned without calling the LLM.
    Returns a dict with the answer, sources, latency, token counts and citation checks.
    LLM errors are not caught here; the caller (app or evaluation) decides how to handle them.
    """
    sources = source_records(docs)
    result: dict[str, Any] = dict(
        sources=sources,
        generation_ms=0.0,
        prompt_tokens=None,
        completion_tokens=None,
        done_reason='',
        context_chars=0,
    )

    if not docs:
        answer = ABSTENTION_MESSAGE
    else:
        context_text = format_docs(docs, strategy=settings.prompt_strategy)  # JSON with [S1], [S2], ... IDs
        result['context_chars'] = len(context_text)
        messages = prompt.format_messages(context=context_text, question=question)

        start = perf_counter()
        response = llm.invoke(messages)
        result['generation_ms'] = (perf_counter() - start) * 1000

        answer = response.content if isinstance(response.content, str) else str(response.content)
        meta = response.response_metadata or {}
        result['prompt_tokens'] = meta.get('prompt_eval_count')
        result['completion_tokens'] = meta.get('eval_count')
        result['done_reason'] = meta.get('done_reason', '')

    # Citation checks: IDs must refer to passages that were actually supplied
    cited = extract_citations(answer)
    supplied = {s['id'] for s in sources}
    result.update(
        answer=answer,
        cited_ids=cited,
        invalid_citation_ids=[c for c in cited if c not in supplied],
    )
    return result


def run_rag_query(question: str, retriever: CustomHybridRetriever, llm: Any, prompt: ChatPromptTemplate,
                  settings: RAGSettings = DEFAULT_SETTINGS) -> dict[str, Any]:
    """Run the full pipeline for one question.

    question -> hybrid retrieval -> JSON context -> strict prompt -> Ollama answer.
    Returns generate_answer()'s dict plus docs, retrieval_ms and total_ms.
    """
    docs, retrieval_ms = retrieve_passages(question, retriever, settings)
    result = generate_answer(question, docs, llm, prompt, settings)
    result.update(
        docs=docs,
        retrieval_ms=retrieval_ms,
        total_ms=retrieval_ms + result['generation_ms'],
    )
    return result


def main() -> None:
    """CLI smoke test: one legal question through the full local pipeline."""
    logging.basicConfig(format='%(message)s')  # third-party loggers stay at WARNING
    logger.setLevel(logging.INFO)
    retriever, llm, prompt = build_pipeline()
    test_query = "According to UDHR Article 26, what education must be free?"
    print(f"\n--- Running RAG Pipeline for Query: '{test_query}' ---")

    result = run_rag_query(test_query, retriever, llm, prompt)

    print(f"\nRetrieved {len(result['docs'])} chunks "
          f"(top_k={DEFAULT_SETTINGS.top_k}, fetch_k={DEFAULT_SETTINGS.fetch_k}).")
    for source in result['sources']:
        print(f"[{source['id']}] {source['title']} | Chunk: {source['chunk_id']}")

    print("\n================ FINAL LEGAL RAG RESPONSE ================")
    print(result['answer'])
    print("==========================================================")
    print(f"Retrieval: {result['retrieval_ms']:.0f} ms | "
          f"Generation: {result['generation_ms']:.0f} ms | "
          f"Citations: {result['cited_ids']} | "
          f"Invalid: {result['invalid_citation_ids']}")


if __name__ == "__main__":
    main()
