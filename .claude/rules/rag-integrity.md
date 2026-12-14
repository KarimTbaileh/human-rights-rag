# RAG integrity rules (always apply)

1. **Preserve retrieval and generation behaviour.** For the same index and question, the hybrid retriever must return the same chunks in the same order, and the same prompt messages must be sent to the LLM. Refactors must keep `tests/test_prompt_strategies.py` (byte-exact prompt snapshots), `tests/test_config.py` (settings hashes) and `tests/test_integration_retrieval.py` (retrieval snapshot and Task 3 cache equality) passing.
2. **Preserve the evaluated configuration:** hybrid dense+BM25, RRF k=60, top_k 10, fetch_k 30, chunks 1500/300, `all-MiniLM-L6-v2`, `qwen2.5-coder:7b`, `strict_json`, rerank off, num_ctx 8192, temperature 0, seed 42, num_predict 512.
3. **Never add, remove or rename `RAGSettings` fields** or edit the `JUDGE` dict. They are hashed into the Task 3 cache keys. New constants go at module level.
4. **Preserve document metadata and citations:** the `document_title`, `chunk_id` and `source_url` keys; source IDs `S1..Sn` in retrieval order; JSON context key order `id, title, chunk_id, source, text`; the `ABSTENTION_MESSAGE` text; and the Streamlit source display (ID, title, chunk ID, link, text).
5. **Preserve all 5 Task 2 prompt strategies** and all 5 Task 3 configurations (A–E), including the prompt wording, byte for byte.
6. **Local only:** Ollama on localhost and cached HF models. Add no cloud LLM APIs, telemetry or network calls in the query path.
7. **Never modify historical evidence:** `evaluation/results/`, `evaluation/cache/`, `evaluation/evaluation_dataset.json`, `prompt_runs/`, `advanced_retrieval_runs/`, root result CSVs, `prompt_cases.json`. Do not rerun Ragas or prompt experiments.
8. **Keep fixed locations:** the index at `./chroma_db` (relative; run from the repo root), the monitoring log at `<repo>/monitoring/rag_requests.jsonl`, and the root data and evidence files (`human_rights_links-2.csv`, `prompt_cases.json`, root result CSVs). Historical runs record these paths.
9. **Never rebuild, write to or delete ChromaDB** (`chroma_db/`, `chroma_db_backup/`) without explicit approval. Opening it read-only for retrieval is fine.
10. **Never silently change** models, prompts, algorithms, datasets or thresholds. If a change is genuinely needed, stop and ask, and document it as a behaviour change.
