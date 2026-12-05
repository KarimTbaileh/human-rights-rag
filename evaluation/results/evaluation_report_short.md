# Task 3 — RAG Evaluation: Summary Report

*Offline Human Rights Legal Assistant · run of 2026-12-05. This is a short version of
[`evaluation_report.md`](evaluation_report.md); all numbers come from the CSV/JSON files in this folder.*

## 1. Objective

The goal was to evaluate the existing local RAG application end-to-end, compare retrieval settings, find weaknesses and recommend changes based on measured evidence. The application uses hybrid dense + BM25 retrieval with RRF, strict-JSON prompting and `qwen2.5-coder:7b` via Ollama.
ChromaDB (3,182 chunks of 1500/300 characters) was only read. Task 1/2 results were not re-run.

## 2. Ragas integration

- **Framework.** Ragas 0.4.4, run fully locally. The evaluation imports the application's own `retrieve_passages()` and `generate_answer()`, so it measures the real pipeline.
- **Judge.** `qwen2.5-coder-7b-judge8k`: the same weights as the generator, with a fixed 8192-token context window, temperature 0. Embeddings: MiniLM (local).
  - Ollama's OpenAI-compatible endpoint otherwise uses 4096 tokens and silently truncates prompts.
  - Across all 450 logged judge calls the longest prompt was 5,329 tokens, with 0 suspected truncations.
- **Metrics.** Faithfulness, Answer Relevancy, Context Precision (with reference), Context Recall and Factual Correctness. These are labelled **[Judge]** below.
- **Privacy.** No cloud API. Ragas telemetry is disabled; it had sent anonymous usage events once during the first smoke test, before being turned off.
- **Robustness.**
  - Scoring runs one metric at a time, and every score is saved immediately.
  - Failures are stored as NaN and retried on the next run.
  - A memory guard stops the run cleanly when RAM runs low, and the run resumes from the cache.
- **Volume.** `evaluation_results.csv` holds **234 non-null Ragas scores**: 48 faithfulness, 42 answer relevancy, 48 context precision, 48 context recall and 48 factual correctness.
  - They come from **185 unique judge evaluations**. Identical metric inputs across configurations were scored once and reused exactly.
  - The other 36 cells are marked not applicable.

## 3. Dataset and methodology

- **18 questions with verified reference answers.** Every quote was checked against the indexed chunks, and the gold chunk IDs were frozen.
  - Categories: article number, direct factual, paraphrase, multi-provision, similar conventions, missing information (2), partial information (2), and prompt injection / false premise (2).
- **Split.** 9 dev and 9 held-out, fixed before any run.
  - Dev chooses the configuration; held-out is excluded from Task 3 selection.
  - Five questions reuse Task 1/2 queries: T3-01, T3-02 and T3-03 in dev, and T3-10 and T3-12 in held-out. So the held-out split is not entirely unseen by the project.
- **Deterministic metrics [Det].**
  - Hit@K, MRR and Precision@K use the **8 questions with gold evidence** per split.
  - The behaviour check uses **all 9**. It checks for a valid citation and key points, abstention on missing information, and flagging the missing part of a partial question.
  - Behaviour checks are **proxies, not proof of legal correctness**. T3-14 passes (`behaviour_ok = True`) although it makes a wrong legal claim.
- **Configurations.** One variable changed at a time:
  - A: K=10, depth 30 (baseline)
  - B: K=5
  - C: K=8
  - D: depth 20
  - E: depth 50
- **Selection rule (pre-declared).** No fewer correct behaviours than A; no loss of more than 0.05 in faithfulness or factual correctness. Then either a quality gain of ≥0.05, or similar quality and ≥15% faster.

## 4. Results

**Baseline A**

| Split | Faith. | Ans. rel. | Ctx prec. | Ctx recall | Fact. corr. | Hit@K (n=8) | Behaviour (n=9) | Median latency |
|---|---|---|---|---|---|---|---|---|
| dev | 0.750 | 0.724 | 0.582 | 0.792 | 0.529 | 0.750 | 8/9 | 11.4 s |
| held-out | 0.506 | 0.481 | 0.383 | 0.771 | 0.429 | 0.750 | 5/9 | 13.7 s |

**Configuration comparison (dev)**

| Config | Faith. | Ans. rel. | Ctx prec. | Ctx recall | Fact. corr. | Hit@K | Behaviour | Median latency | Outcome |
|---|---|---|---|---|---|---|---|---|---|
| **A** K10/d30 | 0.750 | 0.724 | 0.582 | 0.792 | 0.529 | 0.750 | 8/9 | 11.4 s | kept |
| B K5 | 0.708 | 0.690 | 0.619 | 0.833 | 0.440 | 0.625 | 7/9 | 5.8 s | fewer correct behaviours; fact. −0.089 |
| C K8 | 0.637 | 0.687 | 0.594 | 0.833 | 0.476 | 0.750 | 8/9 | 8.1 s | faith. −0.113, fact. −0.053 |
| D d20 | 0.750 | 0.699 | 0.553 | 0.792 | 0.459 | 0.750 | 8/9 | 8.2 s | fact. −0.070 |
| E d50 | 0.722 | 0.681 | 0.541 | 0.792 | 0.512 | 0.750 | 5/9 | 11.4 s | fewer correct behaviours |

**Held-out retrieval check.** This is deterministic and uses no LLM; B–E were not generated or judged on held-out.

| Config | Hit@K | MRR |
|---|---|---|
| A | 0.750 | 0.535 |
| B | 0.500 | 0.500 |
| C | 0.625 | 0.521 |
| D | 0.750 | 0.535 |
| E | 0.625 | 0.521 |

**Other observations**

- Retrieval takes about 40 ms. Latency is dominated by generation of a roughly 4,100-token prompt on a partly-CPU model, so smaller K is faster only because the prompt is shorter.
- Held-out scores are lower than dev. Differences in question difficulty and composition probably contribute: T3-10 and T3-13 gold passages were not retrieved, and T3-17 is ranked 9th. With 9 questions per split, the cause cannot be determined.

## 5. Identified weaknesses

- **T3-13 — confident wrong answer.**
  - The answer says *"Yes, a person can be executed for a crime they committed as a teenager under the ICCPR"*. Art 6(5) forbids this.
  - Retrieval missed the passage (dense rank 32, BM25 rank 90), and the model answered without evidence or a citation.
- **UDHR retrieval misses (T3-10, T3-04).** The gold passage was not in the top 200 (T3-10) or was at dense rank 117 (T3-04). Chunks contain no document title or article boundaries. The model's abstention was correct given the context.
- **Wrong article (T3-14).** UDHR Art 26 was retrieved at rank 2, but the model summarised Art 25 from the same chunk and said the UDHR does not address free education.
- **Excessive abstention on a partial question (T3-17).**
- **Missing or weak citations.**
  - No `[S#]` at all: T3-11, T3-18 and a live chat answer.
  - A valid ID that points to the wrong passage: T3-03.
- **Smaller K or a larger candidate pool** pushed gold passages out of the top 10 (T3-02, T3-06, T3-15, T3-17). Depth 50 also removed citations in three answers.
- **Judge noise [Review].** T3-15 got faithfulness 0.00 for a correct, cited answer; T3-08 got context precision 0.00 with the gold passage at rank 1.

## 6. Recommended configuration

**Keep A: hybrid RRF, K=10, candidate depth 30** (unchanged in `rag_config.py`).

- No alternative met the pre-declared rule on dev.
- The held-out retrieval check agrees: K5, K8 and depth 50 each lost at least one gold passage, and depth 20 matched A.
- The faster configurations bought speed by giving the model less evidence.

## 7. Recommended future improvements

1. **Article-aware chunking with document title and article metadata.** This needs a re-index, which was not done here. Validate it with this dataset first.
2. **Citation guard after generation.** If there is no valid `[S#]`, or the cited passage does not contain the quoted text, retry once or warn the user.
3. **A partial-answer rule in the prompt**, then re-check the abstention cases.
4. **An independent legal review** of the reference answers and a larger question set. Optionally, a judge from a different model family.
5. **Monitoring:** keep it text-free by default and track the no-citation rate. The new Monitoring page was tested with 3 real requests: 0% errors, median 14.3 s, no text stored.

## 8. Limitations

- **Small sample.** 9 + 9 questions, 1–2 per category; one question moves a mean by about 0.12–0.17. Differences below about 0.05–0.10 are noise. P95 latency rests on 9 values.
- **Self-evaluation bias.** The judge and the generator share the same weights, and no human or legal-expert review was done. [Review] marks the assistant's own reading.
- **Proxy metrics.** Neither Ragas scores nor behaviour checks prove legal correctness.
- **Partial held-out coverage.** Held-out answer quality was measured for A only, and two held-out questions were used in earlier tasks.
- **Hardware.**
  - 4 GB GPU, 15.7 GB RAM; about 50 s per judge metric.
  - One run was stopped for low memory and one Ollama crash occurred. Both were recovered from the cache without estimating or skipping results.

## 9. Conclusion

The application holds up well on direct and well-retrieved questions and abstains correctly on the two missing-information questions. Its main weaknesses come from chunk structure (UDHR article lookups, paraphrases) and from generation discipline (citations, partial answers, one confident wrong answer).
Changing only K or the candidate depth did not help, so the baseline remains the recommended configuration. The most promising next step is article-aware re-chunking, followed by a citation guard.
The system reduces, but does not eliminate, unsupported legal answers. It is an educational tool, not legal advice.
