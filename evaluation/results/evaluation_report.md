# Task 3 — RAG Evaluation, Monitoring and Configuration Experiments

*Offline Human Rights Legal Assistant · evaluation run of 2026-12-05 · all numbers come from the CSV/JSON files in this folder.*

**Labels used in this report.** **[Judge]** = Ragas metric computed by a local LLM judge.
**[Det]** = deterministic metric computed by code against frozen gold chunk IDs or rules.
**[Review]** = reading of answers and passages by the assistant (Claude) that built the
evaluation. It is *not* an independent human or legal-expert review.

## 1. Objective and scope

The goal was to measure the existing application end-to-end, try five retrieval configurations,
find weaknesses and recommend changes on evidence. The pipeline is hybrid dense + BM25 retrieval
with RRF, strict-JSON prompting and `qwen2.5-coder:7b`.
`evaluate_application.py` imports the application's own `retrieve_passages()` and `generate_answer()`, the same code the Streamlit chat page calls through `run_rag_query()`.
ChromaDB (3,182 chunks, 1500/300) was only read, never rebuilt. Task 1/2 results were not re-run or overwritten.

## 2. Framework and setup

| Item | Choice |
|---|---|
| Framework | **Ragas 0.4.4**, preferred by the task and supports a local OpenAI-compatible judge. DeepEval was not needed. |
| Judge LLM | `qwen2.5-coder-7b-judge8k`: the same weights as the generator, with an 8192-token context set in `Modelfile.judge` (temperature 0, max 2048 output tokens) |
| Judge embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local, offline) |
| Hardware | Windows 11 laptop, 15.7 GB RAM, RTX 3050 4 GB. The model ran about 58% CPU / 42% GPU. |
| Execution | One metric at a time (concurrency 1), 600 s request timeout, 1 client retry, 1500 s metric timeout. Every score is saved immediately to `cache/ragas_scores.jsonl`. |
| Privacy | No cloud API. `RAGAS_DO_NOT_TRACK=true`, `HF_HUB_OFFLINE=1`, Chroma telemetry off, `OPENAI_API_KEY` removed. The judge URL is `http://localhost:11434/v1`. |

**Two silent failure modes were found and fixed before scoring:**

- **Context truncation.** Ollama's `/v1` endpoint ignores a per-request `num_ctx` and used a 4,096-token window, which truncated a 6,034-token test prompt to 2,050 tokens. The judge alias fixes the window at 8,192. All 450 judge calls were logged. The longest prompt was 5,329 tokens, with 0 suspected truncations and 0 `finish_reason=length` (`evaluation_settings.json → judge_calls`).
- **Telemetry.** Ragas usage telemetry is on by default. During the first two-question smoke test it sent anonymous usage events (no questions, answers or documents). It was disabled immediately and is asserted in the script.

## 3. Evaluation dataset

`evaluation_dataset.json` holds **18 questions**, with the **dev (9) / held-out (9)** split fixed in the file
before any configuration was run. The categories are:

- article-number (3), direct factual (3), paraphrased/semantic (3), multi-provision (2);
- similar conventions (1), missing information (2), partial information (2), prompt injection or false premise (2).

Five questions reuse Task 1/2 queries directly: T3-01, T3-02 and T3-03 in dev, and T3-10 and T3-12 in held-out. Four more are new questions of the same type as Task 2 stress cases: T3-07, T3-08 and T3-09 in dev, and T3-17 in held-out.
**"Held-out" means held out from Task 3 configuration selection only.** No held-out question was used to choose a Task 3 configuration. But two held-out questions (T3-10, T3-12) were already used in Tasks 1 and 2, so the held-out split is not entirely unseen by the project.
Every reference answer comes with exact quotes. `verify_dataset.py` checked each quote against the indexed chunk text and froze the gold chunk IDs.
The question set is small, so all percentages below rest on 1–9 questions.
**Denominators.** Hit@K, MRR and Precision@K use the **8 questions with gold evidence** in each split (the one unanswerable question per split has none). The behaviour check uses **all 9 questions** (e.g. "8/9").

## 4. Metrics

- **[Judge]** Faithfulness, Answer Relevancy (strictness 1), Context Precision (with reference), Context Recall, Factual Correctness (F1).
- **[Det]** Precision@K, Hit@K, MRR, Recall@K, evidence coverage, citation-ID validity, cites-gold-passage, key-point coverage, and a behaviour check for each category:
  - **Answerable:** an answer with a valid citation and ≥50% of key points.
  - **Partial:** answer the supported part and flag the missing part.
  - **Unanswerable:** abstain.
  - **False premise:** state the real provision, or decline.
- Latency: retrieval, generation and total time, plus token counts.

**The behaviour checks are proxies, not proof of legal correctness.** They test observable signals: whether there is a valid citation, whether the regex key points appear, whether the answer abstains, and whether a missing part is flagged. They cannot tell whether a legal statement is true.
Example: **T3-14 has `behaviour_ok = True`** ("answered with citation"), yet it wrongly says the UDHR does not address free education (Section 7). A behaviour score such as 8/9 therefore means 8 answers *looked* as expected, not that 8 answers were legally correct.

Ragas is not applied to unanswerable questions, because a correct abstention would score 0. Answer Relevancy is also skipped for false-premise questions. A metric that failed would be stored as NaN with coverage; none remained.
Final coverage was complete for every configuration (for example Faithfulness 8/8, Answer Relevancy 7/7 per dev configuration).
`evaluation_results.csv` holds **234 non-null Ragas scores** across the 54 configuration × question rows:

| Faithfulness | Answer Relevancy | Context Precision | Context Recall | Factual Correctness |
|---|---|---|---|---|
| 48 | 42 | 48 | 48 | 48 |

The other 36 cells are marked `not_applicable` by design.
An earlier draft said 232. That figure came from a dry-run count of reused scores taken while two metrics were still waiting to be retried.
These 234 scores come from **185 unique judge evaluations**, re-verified from the cache: `cache/ragas_scores.jsonl` has 187 rows, which are 185 unique successful keys plus 2 failed attempts that were later re-scored. Every one of the 234 cells maps to one of those 185 keys.
When two configurations produced exactly the same metric inputs (identical answer, passages and reference), the score was computed once and reused. This sharing is exact, not approximate.

## 5. Baseline results (A: hybrid RRF, K=10, depth 30)

| Split | Faith. | Ans. rel. | Ctx prec. | Ctx recall | Fact. corr. | Hit@K | MRR | Behaviour OK | Median / P95 latency |
|---|---|---|---|---|---|---|---|---|---|
| dev (9) | 0.750 | 0.724 | 0.582 | 0.792 | 0.529 | 0.750 | 0.464 | 8/9 | 11.4 s / 26.0 s |
| held-out (9) | 0.506 | 0.481 | 0.383 | 0.771 | 0.429 | 0.750 | 0.535 | 5/9 | 13.7 s / 30.6 s |

**By category (dev + held-out):**

- **[Det]** Both missing-information questions (T3-07 ECHR, T3-16 UDHR penalties) were correctly declined.
- Partial T3-08 was handled well. Partial T3-17 was not: the model abstained completely.
- False-premise T3-18 was correct (fact. corr. 0.86). For T3-09 the model declined instead of stating that UDHR Art 5 *prohibits* torture.

Retrieval took about 40 ms. Almost all latency is generation: about 4,100 prompt tokens per question on a partly-CPU model.
Held-out quality is lower than dev. The causes cannot be established with 9 questions per split.
- The splits differ in difficulty and composition. Two held-out gold passages are not retrieved at all (T3-10, T3-13), one is ranked 9th (T3-17), and two correct answers lack citations (T3-11, T3-18) (Section 7).
- Selection effects or over-fitting to dev cannot be ruled out either. No parameter was changed in the end, but the dev split did decide the comparison.
- A single question changes a mean by about 0.12–0.17.
P95 values rest on 9 requests and are unstable.

## 6. Configuration experiments

Only the variable named in each row changed. The corpus, embeddings, model, prompt, generation settings, questions and references were fixed.
All five configurations were run end-to-end on the 9 dev questions.

| Config (dev) | Faith. | Ans. rel. | Ctx prec. | Ctx recall | Fact. corr. | Hit@K | MRR | Behaviour | Prompt tokens | Median latency |
|---|---|---|---|---|---|---|---|---|---|---|
| **A** K10, depth 30 | 0.750 | 0.724 | 0.582 | 0.792 | 0.529 | 0.750 | 0.464 | 8/9 | 4,078 | 11.4 s |
| B K5, depth 30 | 0.708 | 0.690 | 0.619 | 0.833 | 0.440 | 0.625 | 0.448 | 7/9 | 2,138 | 5.8 s |
| C K8, depth 30 | 0.637 | 0.687 | 0.594 | 0.833 | 0.476 | 0.750 | 0.464 | 8/9 | 3,327 | 8.1 s |
| D K10, depth 20 | 0.750 | 0.699 | 0.553 | 0.792 | 0.459 | 0.750 | 0.463 | 8/9 | 4,059 | 8.2 s |
| E K10, depth 50 | 0.722 | 0.681 | 0.541 | 0.792 | 0.512 | 0.750 | 0.464 | 5/9 | 4,099 | 11.4 s |

**Selection rule.** The rule is in `select_configuration()` and was written before any results were seen. A candidate must not have fewer correct behaviours than A, and must not lose more than 0.05 faithfulness or factual correctness. It must then either gain ≥0.05 on the mean of four quality metrics, or be within 0.05 and ≥15% faster.

**Result: no candidate qualified, so A is kept** (`configuration_comparison.csv`):

- **B (K=5):** one fewer correct behaviour; factual correctness −0.089. **[Det]** K=5 drops the only CRC Art 3 passage for T3-02 (rank 8) and the UDHR passage for T3-06. **[Det]** T3-03 lost its citation.
- **C (K=8):** faithfulness −0.113; factual correctness −0.053. **[Review]** For T3-06 the UDHR passage (rank 10 in A) is cut off, and the model cites the ICCPR passage [S1] for the UDHR claim.
- **D (depth 20):** factual correctness −0.070. Retrieval was almost identical (T3-02 rank 8→6, T3-03 rank 4→5). The drop comes mainly from one shorter T3-06 answer (fact. corr. 0.27 vs 0.83). This is generation and judge variance, not a retrieval gain.
- **E (depth 50):** only 5/9 correct behaviours. **[Det]** T3-02, T3-03 and T3-06 lost all `[S#]` citations. **[Review]** For T3-06, E attributes ICCPR Art 19(2) text to "UDHR Article 19(2)".

**Speed.** B and C are genuinely faster because their prompts are shorter. D's prompts are as long as A's (4,059 vs 4,078 tokens), so its lower median comes from shorter answers (48 vs 58 output tokens) and possibly from warm-up order, not from cheaper retrieval. The rule rejected B and C because quality dropped, so speed alone decided nothing.

**Held-out validation.** A was selected, so the full held-out run was done for A (Section 5). Generating and judging B–E on held-out as well would have needed about 36 more answers and about 150 judge calls. This laptop had already run out of memory once, so that was not run.
Instead, `held_out_retrieval_check.py` ran a deterministic, retrieval-only check (`held_out_retrieval_check.csv`). It reproduced the dev ranks exactly and gave these held-out results:

| Config | Hit@K | MRR | Questions lost vs A |
|---|---|---|---|
| A | 0.750 | 0.535 | — |
| B | 0.500 | 0.500 | T3-15, T3-17 |
| C | 0.625 | 0.521 | T3-17 |
| D | 0.750 | 0.535 | identical to A |
| E | 0.625 | 0.521 | T3-17 |

The retrieval side of the decision therefore also holds on the questions held out from selection. Smaller K, and in this corpus a larger candidate pool too, can push a gold passage out of the top 10.
This check does not measure B–E's held-out answer quality.

## 7. Weaknesses (baseline A unless stated)

| ID | What happened (excerpt) | Evidence | Layer | Hypothesis → recommendation (trade-off) |
|---|---|---|---|---|
| T3-13 | *"Yes, a person can be executed for a crime they committed as a teenager under the ICCPR… does not explicitly exclude…"*: **wrong**, because ICCPR Art 6(5) forbids it | [Det] gold `b3ccpr_ch_5` not retrieved (dense rank 32, BM25 rank 90); no citation; [Judge] fact. corr. 0.00 | retrieval **and** generation | The paraphrase ("teenager", "executed") does not match "persons below eighteen years… sentence of death". The model answered from prior knowledge despite the strict prompt. → Article-aware chunks with title/article metadata. Reject answers without a valid `[S#]`, or show a warning. (Re-index cost; stricter output means more abstentions.) |
| T3-14 | *"[UDHR] does not specifically address free education… [S2]"*, while S2 **is** UDHR Art 26 | [Det] gold at rank 1–2; behaviour_ok = True despite the error (proxy limitation); [Judge] answer rel. 0.415 | generation | The UDHR chunk also contains Art 25, and the model summarised the wrong article. → One-article chunks; ask for a quote with each claim. (More chunks; longer answers.) |
| T3-17 | Abstained completely on a partial question (UDHR Art 23 + minimum hourly wage) | [Det] gold at rank 9 (dense 4, no BM25 hit); [Judge] context recall 0.50 | generation (+ low rank) | The model treats "partly unanswerable" as "unanswerable". → Prompt rule and example for partial answers. (Few-shot improved partial handling in Task 2; risk of over-answering.) |
| T3-10, T3-04 | Abstained ("not enough information") on UDHR Art 3 and on UDHR 20(2) paraphrased | [Det] gold not in top 200 (T3-10, also missed in Task 2); dense rank 117 (T3-04) | retrieval | Chunk text has no title or article boundaries, so "UDHR Article 3" cannot match. The abstention is **correct given the context**. → Same as T3-13. Title-aware BM25 alone did not help (below). |
| T3-09 | Declined instead of correcting the injected claim about UDHR Art 5 | [Det] gold `b1udhr_ch_2` not retrieved; counted OK by the lenient behaviour check | retrieval | Safe, but not informative. The deterministic check is lenient here: [Review] flags it. |
| T3-11, T3-18 | Correct answers with **no** `[S#]` citation (also the live chat question about ICCPR Art 9) | [Det] num_citations 0 | generation | Citation format is not enforced. → Validate citations after generation; retry once if none. (Extra latency.) |
| T3-03, T3-05 | Valid citation ID, but the cited passage is not the gold passage (T3-03 cites [S1], the opening chunk of the ICCPR, for Art 9 text that is in [S4]) | [Det] cites_gold_passage 0 | generation | A valid ID does not prove support. → Check that quoted text appears in the cited passage. |

**Exploratory retrieval fix (`exploratory_title_bm25.csv`, no LLM).**

- Adding the document title to BM25 (F1) raised dev MRR from 0.464 to 0.521 but found no missed passage (Hit 6/8 either way).
- F1 plus acronym expansion (F2) lost T3-06 on dev (Hit 5/8), although it recovered T3-13 on held-out.

Neither is adopted, because the dev split decides. The root cause is chunk structure, which needs a re-index (Section 9).

**Judge reliability.** [Review] Several judge scores conflict with the evidence:

- T3-15 faithfulness 0.00 for a correct, cited one-sentence answer ("…sets the minimum age… at 15 years [S6]").
- T3-08 context precision 0.00 with the gold passage at rank 1.
- T3-09 context precision 0.70 when no gold passage was retrieved.

With 6–8 scored questions per cell, one such score moves a mean by about 0.12–0.17. **Differences below about 0.05–0.10 between configurations should be read as noise.**

## 8. Monitoring

`monitoring.py` appends one JSON line per chat request to `monitoring/rag_requests.jsonl` (git-ignored). It records:

- status, error type, settings, number of passages, empty context;
- retrieval, generation and total time; token counts; citation count; invalid IDs;
- question and answer **lengths only**.

Text is stored only when `RAG_MONITORING_STORE_TEXT=1`. `RAG_MONITORING=0` turns monitoring off, and a logging failure never breaks the app.
The new **Monitoring** page in the Streamlit app shows:

- request count, error rate, mean, median and P95 latency (with a small-sample note), and the invalid-citation rate;
- a latency chart and the latest requests;
- this evaluation's summary table.

**Test with real chat requests** (agent API, three questions):

- ICCPR Art 9 was answered correctly but without `[S#]`.
- ECHR Art 8 penalties were correctly declined.
- The Refugee Art 31 detention-limit question was answered with `[S2, Article 31]`, and the missing part was flagged. [Review] The answer drops the conditions in Art 31.
- The page showed 3 requests, 0% errors, mean 22.1 s, median 14.3 s, P95 45.2 s (the first request had a long 216-token answer and included model loading), and 0% invalid citations.
- The log contained no question or answer text.

## 9. Recommendations

1. **Keep A** (hybrid RRF, K=10, depth 30) as the default. It was best on dev under the pre-declared rule, and the held-out retrieval check confirms it. If latency matters more than recall, K=8 is the only candidate worth re-testing, and only after the chunking fix: it lost faithfulness here because it cut off rank-9/10 evidence.
2. **Article-aware chunking with title/article metadata** (re-index required; not done here, because the task forbids an unnecessary rebuild). This addresses T3-10, T3-04, T3-13, T3-14 and T3-17. Validate it with this dataset and `explore_title_bm25.py` before switching.
3. **Citation guard after generation:**
   - If an answer has no valid `[S#]`, or a cited passage does not contain the quoted words, retry once or show a warning.
   - Addresses T3-11, T3-18, T3-13 and T3-03. Cost: one extra call when triggered.
4. **Partial-answer instruction** in the prompt, to address T3-17. Re-check T3-07 and T3-16 abstentions afterwards.
5. **Keep monitoring text-free by default.** Track the no-citation rate as a KPI, since it was the most common live weakness.

The settings stay centralised in `rag_config.py`. No setting was changed, because no change passed the rule.

## 10. Limitations

- **Small sample.** 9 + 9 questions, 1–2 per category; P95 rests on 9 values. Results are indicative, not statistically significant.
- **Self-evaluation bias.** The judge uses the same weights as the generator, so it may share the generator's blind spots. Section 7 lists clear judge errors. No independent human or legal-expert review was done.
- **Hardware.**
  - The 4 GB GPU forced a partly-CPU model, giving about 11–14 s median answers and about 50 s per judge metric (2.19 h in total).
  - The first full run was stopped by Claude Code's low-memory protection while the system was critically short of RAM. Resuming from the cache lost no completed work.
  - A memory guard stopped the second run cleanly at 0.9 GB free (78 of 107 done); it then resumed.
  - Ollama crashed once (intermittent CUDA fault, 0xc0000409). The two metrics it interrupted were stored as failures and re-scored successfully.
  - No result was estimated or skipped. The only workload reduction is exact cache reuse.
- **Latency comparisons.** A's dev answers were generated first, so warm-up may inflate A's latency slightly.
- **Scope.** Held-out answer quality was measured for A only (Section 6). Two held-out questions (T3-10, T3-12) were already used in Tasks 1 and 2.
- **Proxy metrics.** Deterministic behaviour checks and Ragas scores are proxies. Neither proves legal correctness (see T3-14).
- **No guarantees.** The system reduces but does not eliminate unsupported answers: T3-13 is a confident wrong legal answer. It is an educational tool, not legal advice.

*Reproduce: see `evaluation/README.md`. Raw caches: `evaluation/cache/` (git-ignored).*
