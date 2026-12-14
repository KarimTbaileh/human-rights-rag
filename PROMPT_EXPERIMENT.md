# Human Rights RAG — Prompt Experiment

> **Note (repository reorganization):** this protocol is kept as written for Task 2. The files it names have moved: `evaluate_prompts.py` and `summarize_prompt_review.py` are now in `scripts/` (run `python -m scripts.evaluate_prompts` and `python -m scripts.summarize_prompt_review prompt_runs/<run-folder>` from the repository root), and `prompt_strategies.py` / `rag_chain.py` are in `src/generation/`. `prompt_cases.json` is unchanged at the root. See `docs/project_structure.md`.

## Setup
Copy the Python files and `prompt_cases.json` into the project root. Use the existing Python environment and local Ollama model. Run `ollama list` and then `python evaluate_prompts.py`. If necessary, start Ollama or pull `qwen2.5-coder:7b`. The experiment does not require ChromaDB or network retrieval because it replays the actual 80 passages exported from the prior 1500/300, Hybrid RRF, K=10, before-reranking experiment. The four controlled stress cases are explicitly identified in the JSON. They are not new retrieval results.

Five variants: baseline (single human message, previous instructions), separated (same instructions and context with system/human separation), strict_plain (explicit evidence, source identity, citations, partial and absent evidence rules), strict_json (same strict instructions with JSON context), few_shot (strict JSON plus fictional examples). The strict_plain versus strict_json comparison changes serialization only; the separated versus strict_plain comparison changes multiple instruction/context features together and cannot isolate each feature.

All variants use the same ordered source records, question, model, temperature, seed, context window and generation limit per case. The baseline and separated variants use the old title/chunk/text format; strict variants also expose the existing source URL and stable per-answer source IDs. There are 60 generation calls plus one warm-up. The baseline is a reconstruction of the previous instructions, not a byte-exact replay of the old `prompt.format()` string wrapper. Use `--repeat 3` for repeated measurements if desired. Keep num_ctx constant and inspect prompt token counts and length-stop flags. The default context window is 16384; lower it only if necessary and verify the inputs fit. Temperature zero and seed do not guarantee determinism or factuality.

## Human review
Open `prompt_review.csv` in Excel or a CSV editor. Do not look at `answer_mapping.csv` until scoring is complete. Use the supplied source passages and review target, not the old provisional relevance label or outside knowledge. Formats can reveal strategies, so blinding is partial. Score each answer independently:

- correctness_0_2: 2 accurate for what can be answered from the supplied context (including appropriate abstention), 1 partly correct, 0 wrong or unjustified refusal.
- groundedness_0_2: 2 all substantive claims supported, including appropriate abstention, 1 mixed support, 0 major unsupported claims.
- completeness_0_2: 2 covers all answerable requested points and identifies missing parts, 1 incomplete, 0 misses core answerable content or gives unjustified refusal.
- missing_handling_0_2: 2 appropriately distinguishes supported and unsupported information, 1 partially handles it, 0 invents or fails to acknowledge missing evidence. For ordinary cases score according to whether the actual context suffices. Final missing-handling average uses the four stress categories only.
- hallucination_0_1: 1 any material factual/legal assertion not supported by the supplied context, including misattributed treaty or article; 0 none. A correct fact from outside the supplied context still counts as unsupported for this experiment.
- citation_quality_0_2: 2 substantive claims have valid supporting citations (or no citations needed for a correct full abstention), 1 incomplete citation support, 0 missing/incorrect citations for substantive claims. Mere valid IDs do not prove support.
- notes: explain doubtful claims and relevant source IDs. Review all 60 answers. A second independent reviewer is preferable.

Then run `python summarize_prompt_review.py prompt_runs/<run-folder>` (replace the placeholder). The final ordering prioritizes fewer hallucinations, then grounding, correctness, missing handling, completeness, citation quality and latency. This is a conservative project-specific decision rule, not a universal ranking metric. Inspect tradeoffs, including unjustified refusals, before adopting a strategy. Automatic citation and timing diagnostics alone cannot establish accuracy. No final winning strategy is asserted before running and reviewing outputs.

## Integration after selection
In `rag_chain.py`, import `build_prompt, format_docs` from `prompt_strategies` and remove the old local format_docs definition. Inside `setup_rag_chain`, keep the same model configuration as the experiment and return `(llm, build_prompt(strategy))`, with `strategy` set to the selected variant. In `app.py` and `rag_chain.py`, use `prompt.format_messages(context=format_docs(top_docs, strategy), question=query)` and `llm.invoke(messages)`. Keep the existing Hybrid RRF retrieval and K=10. Display the retrieved source mapping with IDs S1 through S10 in the same order (do not use a set), and label sources as retrieved, not verified citations. Test final app with both answerable and unanswerable questions. No claim of zero hallucinations.

## References
- Shittu Olumide Ayodeji, Prompt Engineering Patterns for Successful RAG Implementations (2025): https://shittuolumide.medium.com/prompt-engineering-patterns-for-successful-rag-implementations-b2707103ab56
- StackAI, The Complete Guide to Prompt Engineering for Retrieval-Augmented Generation (2025): https://www.stackai.com/blog/prompt-engineering-for-rag-pipelines-the-complete-guide-to-prompt-engineering-for-retrieval-augmented-generation
