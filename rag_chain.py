
import re
from time import perf_counter

from langchain_ollama import ChatOllama

from hybrid_retriever import (
    setup_hybrid_retriever,
    CustomHybridRetriever
)

from prompt_strategies import (
    build_prompt,
    format_docs,
    source_records
)

from rag_config import ABSTENTION_MESSAGE, DEFAULT_SETTINGS


def setup_rag_chain(model_name: str = None, settings=DEFAULT_SETTINGS):
    """
    Sets up the optimized RAG Chain using Hybrid Retrieval,
    Strict JSON Prompting, and Ollama LLM.
    """

    model_name = model_name or settings.model_name

    print(f"Initializing local Ollama LLM with model: {model_name}...")

    llm = ChatOllama(
        model=model_name,
        temperature=settings.temperature,
        seed=settings.seed,
        num_ctx=settings.num_ctx,
        num_predict=settings.num_predict
    )

    # Best prompting strategy based on evaluation (Task 2)
    prompt = build_prompt(settings.prompt_strategy)

    return llm, prompt


def extract_citations(answer: str):
    """Return the source IDs cited in an answer, e.g. '[S1]' or '[S1, S3]' -> ['S1', 'S3']."""
    ids = []
    for group in re.findall(r'\[([^\]]*)\]', answer or ''):
        ids += re.findall(r'\bS\d+\b', group)
    return sorted(set(ids), key=lambda s: int(s[1:]))


def retrieve_passages(question, retriever, settings=DEFAULT_SETTINGS):
    """Step 1 of the pipeline: hybrid retrieval. Returns (docs, latency in ms)."""
    start = perf_counter()
    docs = retriever.invoke(
        question,
        k=settings.top_k,
        method=settings.retrieval_method,
        fetch_k=settings.fetch_k
    )
    return docs, (perf_counter() - start) * 1000


def generate_answer(question, docs, llm, prompt, settings=DEFAULT_SETTINGS):
    """Step 2 of the pipeline: strict JSON prompt + Ollama generation.

    Returns a dict with the answer, latency, token counts and citation checks.
    """
    sources = source_records(docs)
    result = dict(
        sources=sources,
        generation_ms=0.0,
        prompt_tokens=None,
        completion_tokens=None,
        done_reason='',
        context_chars=0,
    )

    # Empty retrieval: abstain without calling the LLM
    if not docs:
        answer = ABSTENTION_MESSAGE

    else:
        # Structured JSON context with [S1], [S2], ... identifiers
        context_text = format_docs(docs, strategy=settings.prompt_strategy)
        result['context_chars'] = len(context_text)

        # Separate system and human messages
        messages = prompt.format_messages(context=context_text, question=question)

        # Local Ollama generation
        start = perf_counter()
        response = llm.invoke(messages)
        result['generation_ms'] = (perf_counter() - start) * 1000

        answer = response.content
        if not isinstance(answer, str):
            answer = str(answer)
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


def run_rag_query(question, retriever, llm, prompt, settings=DEFAULT_SETTINGS):
    """
    Run the full pipeline for one question and return everything needed by the
    app, the monitoring log and the evaluation scripts:

    question -> hybrid retrieval -> JSON context -> strict prompt -> Ollama answer
    """
    docs, retrieval_ms = retrieve_passages(question, retriever, settings)
    result = generate_answer(question, docs, llm, prompt, settings)
    result.update(
        docs=docs,
        retrieval_ms=retrieval_ms,
        total_ms=retrieval_ms + result['generation_ms'],
    )
    return result


if __name__ == "__main__":

    # 1. Setup Hybrid Retriever
    bm25, vector_retriever = setup_hybrid_retriever()

    hybrid_retriever = CustomHybridRetriever(
        bm25,
        vector_retriever
    )

    # 2. Setup Ollama LLM and optimized prompt
    llm, prompt = setup_rag_chain()

    # 3. Test Legal Query
    test_query = (
        "According to UDHR Article 26, "
        "what education must be free?"
    )

    print(f"\n--- Running RAG Pipeline for Query: '{test_query}' ---")

    # 4. Retrieve, build the strict JSON prompt and generate
    result = run_rag_query(test_query, hybrid_retriever, llm, prompt)

    print(f"\nRetrieved {len(result['docs'])} chunks "
          f"(top_k={DEFAULT_SETTINGS.top_k}, fetch_k={DEFAULT_SETTINGS.fetch_k}).")

    # Display retrieved sources
    for source in result['sources']:
        print(f"[{source['id']}] {source['title']} | Chunk: {source['chunk_id']}")

    print("\n================ FINAL LEGAL RAG RESPONSE ================")
    print(result['answer'])
    print("==========================================================")
    print(f"Retrieval: {result['retrieval_ms']:.0f} ms | "
          f"Generation: {result['generation_ms']:.0f} ms | "
          f"Citations: {result['cited_ids']} | "
          f"Invalid: {result['invalid_citation_ids']}")
