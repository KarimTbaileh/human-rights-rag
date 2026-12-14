# Task 3 — RAG Evaluation, Monitoring and Configuration Experiments

This folder evaluates the **real** application pipeline end-to-end with
[Ragas](https://docs.ragas.io/en/stable/) (0.4.4) using a **local** Ollama judge, plus
deterministic retrieval and behaviour metrics. The final write-up is
[`results/evaluation_report.md`](results/evaluation_report.md).

```text
evaluation/
├── evaluation_dataset.json     # 18 verified questions (9 dev / 9 held-out), reference answers, gold chunk IDs
├── verify_dataset.py           # checks every reference quote against ChromaDB and freezes the gold chunk IDs
├── evaluate_application.py     # generate -> ragas -> report (resumable, cached)
├── evaluation_metrics.py       # deterministic metrics (Precision@K, Hit@K, MRR, citations, abstention ...)
├── held_out_retrieval_check.py # retrieval-only check of all configurations on dev + held-out (no LLM)
├── explore_title_bm25.py       # exploratory retrieval-only test: title-aware BM25 / acronym expansion
├── Modelfile.judge             # local judge = qwen2.5-coder:7b with an 8192-token context
├── requirements-evaluation.txt # exact extra packages (installed on top of the project environment)
├── cache/                      # resumable caches and judge-call logs (git-ignored)
└── results/                    # CSV / JSON results and the report
```

## What is evaluated

```text
question -> CustomHybridRetriever (dense + BM25, RRF) -> strict JSON prompt
         -> qwen2.5-coder:7b (Ollama, temperature 0, seed 42, num_ctx 8192) -> answer + [S#] citations
```

`evaluate_application.py` imports the project's own `retrieve_passages()` and
`generate_answer()` from `src/generation/rag_chain.py` (the same functions the Streamlit app uses
through `run_rag_query()`), so the evaluation measures the application, not a copy.

| Metric | Type | Notes |
|---|---|---|
| Faithfulness | Ragas, LLM judge | share of answer statements supported by the retrieved passages |
| Answer Relevancy | Ragas, LLM judge + MiniLM embeddings | `strictness=1` (at temperature 0 the default 3 questions would be identical) |
| Context Precision (with reference) | Ragas, LLM judge | are useful passages ranked high? one judge call per passage |
| Context Recall | Ragas, LLM judge | share of reference-answer statements supported by the passages (≠ Recall@K) |
| Factual Correctness (F1) | Ragas, LLM judge | claim overlap between answer and reference answer |
| Precision@K, Hit@K, MRR, Recall@K, evidence coverage | deterministic | against the frozen gold chunk IDs |
| Citation-ID validity, cites-gold-passage | deterministic | valid ID ≠ the citation supports the claim |
| Behaviour check | deterministic proxy | abstention, partial answer, false premise, excessive abstention; signals only, not proof of legal correctness |
| Latency, tokens | measured | retrieval / generation / total; P95 is unstable with n<20 |

Ragas is **not** run on unanswerable questions (a correct abstention would score 0);
those are judged by the behaviour check. Answer Relevancy is not used for
false-premise requests. Failed or undefined metrics are stored as NaN with the
error message and reported as coverage (e.g. `14/16`), never as 0.

## Setup (once)

```powershell
# 1. extra packages (see the comment in the file about scikit-network)
uv pip install -r evaluation/requirements-evaluation.txt
uv pip install --no-deps ragas==0.4.4

# 2. local judge model (same weights as qwen2.5-coder:7b, no extra download)
ollama create qwen2.5-coder-7b-judge8k -f evaluation/Modelfile.judge

# 3. optional: re-verify the dataset against the current ChromaDB
python evaluation/verify_dataset.py
```

Why a separate judge alias? Ragas talks to Ollama through its OpenAI-compatible
endpoint (`/v1`), which **ignores** a per-request `num_ctx`. On this 4 GB GPU Ollama
then uses a 4096-token window and *silently truncated* a 6,034-token test prompt to
2,050 tokens. The alias fixes the window at 8192; every judge call's token usage is
logged in `cache/judge_calls.jsonl` and checked for truncation.

## Run

Run from the project root with the project environment active and Ollama running.

```powershell
# smoke test: 2 questions
python evaluation/evaluate_application.py generate --configs A --split all --limit 2
python evaluation/evaluate_application.py ragas    --configs A --split all --limit 2

# full experiment
python evaluation/evaluate_application.py generate --configs A --split all
python evaluation/evaluate_application.py generate --configs B,C,D,E --split dev
python evaluation/evaluate_application.py ragas    --configs A --split all
python evaluation/evaluate_application.py ragas    --configs B,C,D,E --split dev
python evaluation/evaluate_application.py report
```

| Key | Configuration | Changed variable |
|---|---|---|
| A | Hybrid RRF, K=10, depth 30 (baseline) | — |
| B | K=5, depth 30 | Top-K |
| C | K=8, depth 30 | Top-K |
| D | K=10, depth 20 | candidate depth |
| E | K=10, depth 50 | candidate depth |

Everything else (corpus, embeddings, 1500/300 chunks, model, prompt, generation
parameters, questions, references) is fixed. The selection rule is written in
`select_configuration()` and was fixed before the results were seen; a configuration
chosen on the dev split must then be confirmed on the held-out split.

**Caching / resuming.** Each stage skips work that is already in `cache/`. A pipeline
run is keyed by configuration + question; a generation is keyed by model, prompt,
generation parameters, question **and the exact retrieved passages**, so two
configurations that retrieve identical passages reuse the same answer (marked
`generation_reused`). Ragas scores are keyed by metric, judge settings and the exact
inputs. Interrupted runs can simply be started again.

**Unstable GPU.** The script retries transient Ollama/CUDA failures three times. If the
GPU keeps failing, add `--num-gpu 0` to the `generate` command to run generation on the
CPU (slower; record it in the report).

**Limited memory.** Scoring is sequential (one metric, one judge call at a time) and every
score is saved immediately. Useful options for the `ragas` stage:

```powershell
# how many scores are reused from the cache (identical metric + judge + inputs) and what is left
python evaluation/evaluate_application.py ragas --configs B,C,D,E --split dev --dry-run
# stop gracefully (and resume later with the same command) if free RAM stays below 1 GB for 2 minutes
python evaluation/evaluate_application.py ragas --configs B,C,D,E --split dev --min-free-gb 1.0
```

The generator is unloaded from Ollama before judging, and the judge is unloaded afterwards,
so only one 7B model is in memory at a time. A metric that fails (e.g. Ollama crashed) is
stored as NaN with its error and retried automatically on the next run.

## Results (run of 2026-12-05)

| Config (dev, 9 questions) | Faith. | Ans. rel. | Ctx prec. | Ctx recall | Fact. corr. | Hit@K | Behaviour | Median latency |
|---|---|---|---|---|---|---|---|---|
| **A** K10, depth 30 (kept) | 0.750 | 0.724 | 0.582 | 0.792 | 0.529 | 0.750 | 8/9 | 11.4 s |
| B K5 | 0.708 | 0.690 | 0.619 | 0.833 | 0.440 | 0.625 | 7/9 | 5.8 s |
| C K8 | 0.637 | 0.687 | 0.594 | 0.833 | 0.476 | 0.750 | 8/9 | 8.1 s |
| D depth 20 | 0.750 | 0.699 | 0.553 | 0.792 | 0.459 | 0.750 | 8/9 | 8.2 s |
| E depth 50 | 0.722 | 0.681 | 0.541 | 0.792 | 0.512 | 0.750 | 5/9 | 11.4 s |

Baseline A on the held-out split: faithfulness 0.506, answer relevancy 0.481, context
precision 0.383, context recall 0.771, factual correctness 0.429, Hit@K 0.750, behaviour 5/9.
Hit@K uses the 8 questions with gold evidence per split; behaviour uses all 9. No alternative met the pre-declared rule, so the baseline was kept; the retrieval-only
held-out check agreed (K5, K8 and depth 50 each lost at least one gold passage). Full analysis,
weaknesses and limitations: [`results/evaluation_report.md`](results/evaluation_report.md).

## Privacy

Everything runs locally. The script sets `RAGAS_DO_NOT_TRACK=true` (Ragas usage
telemetry is on by default), `HF_HUB_OFFLINE=1` and Chroma `ANONYMIZED_TELEMETRY=False`,
removes `OPENAI_API_KEY` from its environment, and points the OpenAI client at
`http://localhost:11434/v1`.
