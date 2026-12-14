"""Task 3 - end-to-end evaluation of the Human Rights RAG application with Ragas.

Pipeline under test (the real project functions, not a re-implementation):
    question -> CustomHybridRetriever (dense + BM25 + RRF) -> strict JSON prompt
             -> qwen2.5-coder:7b via Ollama -> answer + [S#] citations

Stages (each one is resumable; finished work is cached in evaluation/cache/):
    generate  run retrieval + generation for the chosen configurations/split
    ragas     score the generated answers with Ragas, using a LOCAL Ollama judge
    report    build the CSV/JSON result files in evaluation/results/

Examples (run from the project root):
    python evaluation/evaluate_application.py generate --configs A --split all --limit 2   # smoke test
    python evaluation/evaluate_application.py generate --configs A,B,C,D,E --split dev
    python evaluation/evaluate_application.py ragas    --configs A,B,C,D,E --split dev
    python evaluation/evaluate_application.py report

Privacy: everything runs on this machine. Ragas telemetry, Hugging Face network
access and Chroma telemetry are switched off below, and the OpenAI client only
talks to Ollama's local OpenAI-compatible endpoint.
"""
# ----------------------------------------------------------------------------
# Privacy guards: must run BEFORE ragas / huggingface / chromadb are imported.
# ----------------------------------------------------------------------------
import os

os.environ['RAGAS_DO_NOT_TRACK'] = 'true'      # Ragas usage telemetry is ON by default
os.environ['HF_HUB_OFFLINE'] = '1'             # use the cached embedding model only
os.environ['ANONYMIZED_TELEMETRY'] = 'False'   # Chroma telemetry
os.environ.pop('OPENAI_API_KEY', None)         # never reach the real OpenAI API

import argparse
import asyncio
import csv
import hashlib
import json
import math
import platform
import re
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
# ChromaDB cannot open absolute paths with non-ASCII characters (Arabic folder
# name), so work from the project root and use the app's relative './chroma_db'.
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVAL_DIR))

from src.core.rag_config import RAGSettings  # noqa: E402
import evaluation_metrics as em     # noqa: E402

CACHE_DIR = EVAL_DIR / 'cache'
RESULTS_DIR = EVAL_DIR / 'results'
DATASET_PATH = EVAL_DIR / 'evaluation_dataset.json'
RUNS_FILE = CACHE_DIR / 'pipeline_runs.jsonl'
GEN_FILE = CACHE_DIR / 'generations.jsonl'
SCORES_FILE = CACHE_DIR / 'ragas_scores.jsonl'
JUDGE_CALLS_FILE = CACHE_DIR / 'judge_calls.jsonl'

# ----------------------------------------------------------------------------
# Configurations. Only retrieval depth changes; corpus, embeddings, chunking,
# model, prompt and generation parameters are identical in every configuration.
# The baseline values are written out explicitly so that later edits to
# rag_config.DEFAULT_SETTINGS cannot silently change the Task 3 baseline.
# ----------------------------------------------------------------------------
BASELINE = RAGSettings(retrieval_method='hybrid', top_k=10, fetch_k=30, rerank=False,
                       model_name='qwen2.5-coder:7b', prompt_strategy='strict_json',
                       temperature=0.0, seed=42, num_ctx=8192, num_predict=512,
                       chunk_size=1500, chunk_overlap=300)
CONFIGS = {
    'A': ('A_baseline_K10_depth30', BASELINE),
    'B': ('B_K5_depth30', replace(BASELINE, top_k=5)),
    'C': ('C_K8_depth30', replace(BASELINE, top_k=8)),
    'D': ('D_K10_depth20', replace(BASELINE, fetch_k=20)),
    'E': ('E_K10_depth50', replace(BASELINE, fetch_k=50)),
}

# ----------------------------------------------------------------------------
# Local Ragas judge. 'qwen2.5-coder-7b-judge8k' is qwen2.5-coder:7b with
# num_ctx=8192 baked in (evaluation/Modelfile.judge), because Ollama's
# OpenAI-compatible endpoint ignores per-request num_ctx and otherwise uses a
# 4096-token window on this GPU, which silently truncated long judge prompts.
# ----------------------------------------------------------------------------
JUDGE = dict(model='qwen2.5-coder-7b-judge8k', base_model='qwen2.5-coder:7b', num_ctx=8192,
             max_tokens=2048, temperature=0.0, base_url='http://localhost:11434/v1',
             request_timeout_s=600, client_max_retries=1, metric_timeout_s=1500,
             embeddings='sentence-transformers/all-MiniLM-L6-v2', answer_relevancy_strictness=1)

UNDEFINED = 'undefined'
RAGAS_METRICS = ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall', 'factual_correctness']
# Which Ragas metrics are meaningful for each expected behaviour. Abstention on
# unanswerable questions is judged by the deterministic behaviour check instead
# (Ragas would score a correct abstention as 0, which would be misleading).
APPLICABLE = {
    'answerable': RAGAS_METRICS,
    'partial': RAGAS_METRICS,
    'false_premise': ['faithfulness', 'context_precision', 'context_recall', 'factual_correctness'],
    'unanswerable': [],
}


# ============================================================================ helpers

def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()[:20]


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line cut by an interrupted run
    return rows


def append_jsonl(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_cases(split, limit=None, ids=None):
    cases = json.loads(DATASET_PATH.read_text(encoding='utf-8'))['cases']
    if split != 'all':
        cases = [c for c in cases if c['split'] == split]
    if ids:
        cases = [c for c in cases if c['id'] in ids]
    return cases[:limit] if limit else cases


def parse_configs(text):
    keys = [k.strip().upper() for k in text.split(',') if k.strip()]
    unknown = [k for k in keys if k not in CONFIGS]
    if unknown:
        raise SystemExit(f'Unknown configuration(s): {unknown}. Choose from {list(CONFIGS)}')
    return keys


def run_key(config_key, case):
    name, settings = CONFIGS[config_key]
    return f'{name}|{sha(settings.as_dict())}|{case["id"]}|{sha(case["question"])}'


def contexts_for_judge(retrieved):
    """What the judge sees: the same passages, titles and IDs the generator saw."""
    return [f'[{r["source_id"]}] Document: {r["title"]}\n{r["text"]}' for r in retrieved]


def normalise(text):
    return re.sub(r'\s+', ' ', (text or '').replace('“', '"').replace('”', '"')).strip().lower()


def package_versions():
    names = ['ragas', 'langchain', 'langchain-core', 'langchain-community', 'langchain-ollama',
             'langchain-chroma', 'langchain-huggingface', 'langchain-openai', 'chromadb',
             'sentence-transformers', 'torch', 'transformers', 'rank-bm25', 'openai', 'instructor',
             'datasets', 'streamlit', 'pandas', 'numpy', 'pydantic']
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = 'not installed'
    return out


# ============================================================================ stage 1: generate

def with_retries(func, attempts=3, wait_s=15):
    """Retry transient Ollama failures (this machine intermittently fails CUDA
    initialisation: 'llama-server process has terminated ... CUDA error')."""
    for attempt in range(1, attempts + 1):
        try:
            return func(), attempt
        except Exception as exc:
            text = str(exc)
            transient = any(t in text for t in ('CUDA', 'terminated', 'connect', 'Connection', 'status code: 500'))
            if not transient or attempt == attempts:
                raise
            print(f'   transient Ollama error (attempt {attempt}/{attempts}): {text[:120]} - retrying in {wait_s} s',
                  flush=True)
            time.sleep(wait_s)


def stage_generate(config_keys, cases, num_gpu=None):
    from src.retrieval.hybrid_retriever import setup_hybrid_retriever, CustomHybridRetriever
    from src.generation.rag_chain import setup_rag_chain, retrieve_passages, generate_answer

    done = {r['run_key'] for r in read_jsonl(RUNS_FILE) if not r.get('error')}
    generations = {g['gen_key']: g for g in read_jsonl(GEN_FILE) if not g.get('error')}
    todo = [(k, c) for k in config_keys for c in cases if run_key(k, c) not in done]
    print(f'{len(todo)} pipeline run(s) to do, {len(config_keys) * len(cases) - len(todo)} already cached.')
    if not todo:
        return

    retriever = CustomHybridRetriever(*setup_hybrid_retriever())
    # Generation settings are identical across configurations, so one LLM object is enough.
    llm, prompt = setup_rag_chain(settings=BASELINE)
    if num_gpu is not None:  # CPU fallback: --num-gpu 0 keeps all layers on the CPU
        llm = llm.model_copy(update={'num_gpu': num_gpu})
    # Warm-up (not measured): loads embeddings, BM25 and the Ollama model into memory.
    retriever.invoke('warm up', k=1, method='hybrid')
    with_retries(lambda: llm.invoke('Reply with OK.'))

    for i, (key, case) in enumerate(todo, 1):
        name, settings = CONFIGS[key]
        record = dict(run_key=run_key(key, case), config_key=key, config=name, settings=settings.as_dict(),
                      question_id=case['id'], split=case['split'], category=case['category'],
                      expected_answerability=case['expected_answerability'], question=case['question'],
                      timestamp=datetime.now(timezone.utc).isoformat(timespec='seconds'))
        try:
            docs, retrieval_ms = retrieve_passages(case['question'], retriever, settings)
            retrieved = [dict(rank=r, source_id=f'S{r}', title=d.metadata.get('document_title', ''),
                              chunk_id=d.metadata.get('chunk_id', ''), url=d.metadata.get('source_url', ''),
                              text=d.page_content) for r, d in enumerate(docs, 1)]
            # Identical model + prompt + question + context => identical generation input.
            gen_key = sha(dict(model=settings.model_name, strategy=settings.prompt_strategy,
                               temperature=settings.temperature, seed=settings.seed, num_ctx=settings.num_ctx,
                               num_predict=settings.num_predict, question=case['question'],
                               context=[(r['chunk_id'], sha(r['text'])) for r in retrieved]))
            if gen_key in generations:
                gen, cached = generations[gen_key], True
            else:
                result, attempts = with_retries(
                    lambda: generate_answer(case['question'], docs, llm, prompt, settings))
                gen = dict(gen_key=gen_key, attempts=attempts, num_gpu=num_gpu, answer=result['answer'], generation_ms=result['generation_ms'],
                           prompt_tokens=result['prompt_tokens'], completion_tokens=result['completion_tokens'],
                           done_reason=result['done_reason'], context_chars=result['context_chars'],
                           cited_ids=result['cited_ids'], invalid_citation_ids=result['invalid_citation_ids'],
                           timestamp=record['timestamp'])
                append_jsonl(GEN_FILE, gen)
                generations[gen_key] = gen
                cached = False
            record.update(retrieved=retrieved, retrieval_ms=retrieval_ms, gen_key=gen_key,
                          generation_reused=cached, error='')
            status = f'retrieval {retrieval_ms:.0f} ms, generation {gen["generation_ms"] / 1000:.1f} s' + (
                ' (reused identical generation)' if cached else '')
        except Exception as exc:  # record the failure and continue with the next question
            record.update(retrieved=[], error=f'{type(exc).__name__}: {exc}')
            status = 'ERROR ' + record['error'][:200]
        append_jsonl(RUNS_FILE, record)
        print(f'[{i}/{len(todo)}] {name} {case["id"]}: {status}', flush=True)


# ============================================================================ memory guard (limited hardware)

def free_ram_gb():
    """Available physical RAM in GB (Windows API via ctypes; no extra package). None if unknown."""
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                        ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                        ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.ullAvailPhys / 1024 ** 3
    except Exception:
        return None


def unload_ollama_model(model):
    """Ask Ollama to release a model from RAM/VRAM now (keep_alive=0). Never raises."""
    try:
        import httpx
        httpx.post('http://localhost:11434/api/generate', json={'model': model, 'keep_alive': 0}, timeout=60)
        print(f'Unloaded Ollama model {model}.')
    except Exception as exc:
        print(f'Could not unload {model}: {exc}')


# ============================================================================ stage 2: ragas

class JudgeCallLog:
    """httpx hook that records token usage of every judge call, to detect context overflow."""

    def __init__(self):
        self.context = {}

    async def __call__(self, response):
        try:
            await response.aread()
            body = response.json()
            usage = body.get('usage') or {}
            request_chars = len(response.request.content or b'')
            prompt_tokens = usage.get('prompt_tokens')
            append_jsonl(JUDGE_CALLS_FILE, dict(
                **self.context, status=response.status_code, prompt_tokens=prompt_tokens,
                completion_tokens=usage.get('completion_tokens'), request_chars=request_chars,
                finish_reason=(body.get('choices') or [{}])[0].get('finish_reason'),
                # >8 characters per token means Ollama probably dropped part of the prompt
                suspected_truncation=bool(prompt_tokens and request_chars / prompt_tokens > 8),
                timestamp=datetime.now(timezone.utc).isoformat(timespec='seconds')))
        except Exception:
            pass  # logging must never break the evaluation


def build_ragas_metrics(call_log):
    import httpx
    import ragas._analytics as ragas_analytics
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (AnswerRelevancy, ContextPrecisionWithReference, ContextRecall,
                                           FactualCorrectness, Faithfulness)
    from ragas.cache import DiskCacheBackend

    assert ragas_analytics.do_not_track(), 'Ragas telemetry must be disabled'
    client = AsyncOpenAI(base_url=JUDGE['base_url'], api_key='local-ollama-no-key',
                         timeout=JUDGE['request_timeout_s'], max_retries=JUDGE['client_max_retries'],
                         http_client=httpx.AsyncClient(timeout=JUDGE['request_timeout_s'],
                                                       event_hooks={'response': [call_log]}))
    # Per-judge-model cache: Ragas' cache key does not include the model name.
    cache = DiskCacheBackend(cache_dir=str(CACHE_DIR / f'ragas_llm_cache_{JUDGE["model"]}'))
    llm = llm_factory(JUDGE['model'], provider='openai', client=client, cache=cache,
                      temperature=JUDGE['temperature'], max_tokens=JUDGE['max_tokens'])
    embeddings = HuggingFaceEmbeddings(model=JUDGE['embeddings'])
    return {
        'faithfulness': Faithfulness(llm=llm),
        # strictness=1: at temperature 0 the default 3 generated questions would be identical.
        'answer_relevancy': AnswerRelevancy(llm=llm, embeddings=embeddings,
                                            strictness=JUDGE['answer_relevancy_strictness']),
        'context_precision': ContextPrecisionWithReference(llm=llm),
        'context_recall': ContextRecall(llm=llm),
        'factual_correctness': FactualCorrectness(llm=llm),  # mode='f1'
    }


def metric_inputs(metric, case, record, answer):
    contexts = contexts_for_judge(record['retrieved'])
    q, ref = case['question'], case['reference_answer']
    return {
        'faithfulness': dict(user_input=q, response=answer, retrieved_contexts=contexts),
        'answer_relevancy': dict(user_input=q, response=answer),
        'context_precision': dict(user_input=q, reference=ref, retrieved_contexts=contexts),
        'context_recall': dict(user_input=q, retrieved_contexts=contexts, reference=ref),
        'factual_correctness': dict(response=answer, reference=ref),
    }[metric]


def stage_ragas(config_keys, cases, metrics_filter=None, dry_run=False, min_free_gb=1.5):
    case_by_id = {c['id']: c for c in cases}
    keys = {run_key(k, c) for k in config_keys for c in cases}
    runs = [r for r in latest_runs() if r['run_key'] in keys and not r.get('error')]
    generations = {g['gen_key']: g for g in read_jsonl(GEN_FILE)}
    # Finished = scored successfully, or deterministically undefined (NaN). Real failures are retried.
    scores = {s['score_key'] for s in read_jsonl(SCORES_FILE)
              if s.get('error', '') == '' or s['error'].startswith(UNDEFINED)}

    jobs, reused = [], 0
    for r in runs:
        case = case_by_id[r['question_id']]
        answer = generations[r['gen_key']]['answer']
        for m in APPLICABLE[case['expected_answerability']]:
            if metrics_filter and m not in metrics_filter:
                continue
            inputs = metric_inputs(m, case, r, answer)
            key = sha(dict(metric=m, judge=JUDGE, inputs=inputs))
            if key in scores:
                reused += 1   # identical metric + judge + inputs already scored -> exact cache hit
            else:
                jobs.append((r, case, m, inputs, key))
                scores.add(key)  # same inputs in two configurations -> score once
    print(f'{reused} metric score(s) reused from cache (identical inputs), '
          f'{len(jobs)} Ragas metric evaluation(s) to run.')
    if dry_run:
        for r, case, m, _, _ in jobs:
            print(f'  to run: {r["config"]} {case["id"]} {m}')
        return
    if not jobs:
        return
    # Only one LLM in memory: release the generator before loading the judge.
    unload_ollama_model(BASELINE.model_name)

    call_log = JudgeCallLog()
    metrics = build_ragas_metrics(call_log)

    async def score_all():
        for i, (r, case, m, inputs, key) in enumerate(jobs, 1):
            free = free_ram_gb()
            for _ in range(4):  # short dips are common: wait up to 2 minutes for memory to recover
                if free is None or free >= min_free_gb:
                    break
                print(f'Low memory ({free:.1f} GB free), waiting 30 s ...', flush=True)
                await asyncio.sleep(30)
                free = free_ram_gb()
            if free is not None and free < min_free_gb:
                # Stop gracefully: every finished score is already saved, a re-run resumes here.
                print(f'STOPPED: only {free:.1f} GB RAM free (< {min_free_gb} GB). '
                      f'{i - 1}/{len(jobs)} done and saved; re-run the same command to resume.', flush=True)
                return False
            call_log.context = dict(score_key=key, metric=m, question_id=case['id'], config=r['config'])
            start = time.perf_counter()
            value, error = math.nan, ''
            try:
                result = await asyncio.wait_for(metrics[m].ascore(**inputs), JUDGE['metric_timeout_s'])
                value = float(result.value) if result.value is not None else math.nan
                if math.isnan(value):
                    error = UNDEFINED + ' (metric returned NaN)'
            except Exception as exc:  # record failures as NaN + message; never invent a score
                error = f'{type(exc).__name__}: {str(exc)[:300]}'
            seconds = time.perf_counter() - start
            append_jsonl(SCORES_FILE, dict(score_key=key, metric=m, question_id=case['id'],
                                           first_config=r['config'], value=None if math.isnan(value) else value,
                                           error=error, seconds=round(seconds, 1), judge=JUDGE['model'],
                                           timestamp=datetime.now(timezone.utc).isoformat(timespec='seconds')))
            shown = 'NaN' if math.isnan(value) else f'{value:.3f}'
            print(f'[{i}/{len(jobs)}] {r["config"]} {case["id"]} {m}: {shown} ({seconds:.0f} s, '
                  f'{free_ram_gb() or 0:.1f} GB RAM free){" " + error if error else ""}', flush=True)
        return True

    finished = asyncio.run(score_all())
    unload_ollama_model(JUDGE['model'])  # free RAM/VRAM between stages
    if not finished:
        sys.exit(3)


# ============================================================================ stage 3: report

def latest_runs():
    """Last successful record per run_key (re-runs after an error replace the failed one)."""
    latest = {}
    for r in read_jsonl(RUNS_FILE):
        if r['run_key'] not in latest or not r.get('error'):
            latest[r['run_key']] = r
    return list(latest.values())


def evaluate_rows(config_keys=None, cases=None):
    """Join pipeline runs, generations, Ragas scores and deterministic metrics."""
    cases = cases or load_cases('all')
    case_by_id = {c['id']: c for c in cases}
    config_keys = config_keys or list(CONFIGS)
    wanted = {run_key(k, c) for k in config_keys for c in cases}
    generations = {g['gen_key']: g for g in read_jsonl(GEN_FILE)}
    score_rows = read_jsonl(SCORES_FILE)
    scores = {}
    for s in score_rows:  # successful score wins over an earlier failure
        if s['score_key'] not in scores or s.get('error', '') == '':
            scores[s['score_key']] = s

    rows, passages = [], []
    for r in sorted(latest_runs(), key=lambda r: (r['config'], r['question_id'])):
        if r['run_key'] not in wanted:
            continue
        case = case_by_id[r['question_id']]
        settings = r['settings']
        row = dict(config=r['config'], question_id=case['id'], split=case['split'], category=case['category'],
                   expected_answerability=case['expected_answerability'], question=case['question'],
                   top_k=settings['top_k'], fetch_k=settings['fetch_k'], pipeline_error=r.get('error', ''))
        if r.get('error'):
            rows.append(row)
            continue
        gen = generations[r['gen_key']]
        ids = [p['chunk_id'] for p in r['retrieved']]
        flags = em.relevance_flags(ids, case['expected_chunk_ids'])
        k = settings['top_k']
        has_gold = bool(case['expected_chunk_ids'])
        cited = gen['cited_ids']
        gold_ids = {p['source_id'] for p, f in zip(r['retrieved'], flags) if f}
        behaviour = em.behaviour_check(case, gen['answer'], cited, gen['invalid_citation_ids'])
        row.update(
            retrieved_count=len(ids),
            retrieved_chunk_ids=' '.join(ids),
            retrieved_titles=' | '.join(p['title'] for p in r['retrieved']),
            expected_chunk_ids=' '.join(case['expected_chunk_ids']),
            first_relevant_rank=next((i for i, f in enumerate(flags, 1) if f), ''),
            precision_at_k=em.precision_at_k(flags, k) if has_gold else math.nan,
            hit_at_k=em.hit_at_k(flags, k) if has_gold else math.nan,
            reciprocal_rank=em.reciprocal_rank(flags) if has_gold else math.nan,
            recall_at_k=em.recall_at_k(ids, case['expected_chunk_ids'], k),
            evidence_coverage=em.evidence_coverage(r['retrieved'], case['evidence_rules'], normalise),
            answer=gen['answer'],
            reference_answer=case['reference_answer'],
            cited_ids=' '.join(cited),
            num_citations=len(cited),
            invalid_citation_ids=' '.join(gen['invalid_citation_ids']),
            citation_ids_valid=float(not gen['invalid_citation_ids']) if cited else math.nan,
            cites_gold_passage=float(bool(set(cited) & gold_ids)) if (cited and has_gold) else math.nan,
            **behaviour,
            retrieval_ms=round(r['retrieval_ms'], 1),
            generation_ms=round(gen['generation_ms'], 1),
            total_ms=round(r['retrieval_ms'] + gen['generation_ms'], 1),
            generation_reused=r['generation_reused'],
            prompt_tokens=gen['prompt_tokens'], completion_tokens=gen['completion_tokens'],
            done_reason=gen['done_reason'], context_chars=gen['context_chars'],
            possible_generation_truncation=bool(gen['prompt_tokens'] and
                                                gen['prompt_tokens'] + settings['num_predict'] > settings['num_ctx']),
        )
        errors = []
        for m in RAGAS_METRICS:
            if m not in APPLICABLE[case['expected_answerability']]:
                row[m] = math.nan
                row[f'{m}_status'] = 'not_applicable'
                continue
            key = sha(dict(metric=m, judge=JUDGE, inputs=metric_inputs(m, case, r, gen['answer'])))
            s = scores.get(key)
            if s is None:
                row[m], row[f'{m}_status'] = math.nan, 'not_run'
            elif s.get('error'):
                row[m] = math.nan
                row[f'{m}_status'] = 'undefined' if s['error'].startswith(UNDEFINED) else 'failed'
                errors.append(f'{m}: {s["error"]}')
            else:
                row[m], row[f'{m}_status'] = s['value'], 'ok'
        row['ragas_errors'] = ' || '.join(errors)
        rows.append(row)
        for p, f in zip(r['retrieved'], flags):
            passages.append(dict(config=r['config'], question_id=case['id'], rank=p['rank'], source_id=p['source_id'],
                                 title=p['title'], chunk_id=p['chunk_id'], url=p['url'], is_relevant=f,
                                 cited_in_answer=int(p['source_id'] in cited), text=p['text']))
    return rows, passages


def summarise(rows, group_keys):
    """Aggregate per group. Ragas means use only applicable, successfully scored rows."""
    out = []
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in group_keys), []).append(r)
    for key, rs in groups.items():
        ok = [r for r in rs if not r.get('pipeline_error')]
        s = dict(zip(group_keys, key), questions=len(rs), pipeline_errors=len(rs) - len(ok))
        for m in RAGAS_METRICS:
            applicable = [r for r in ok if r.get(f'{m}_status') != 'not_applicable']
            scored = [r for r in applicable if r.get(f'{m}_status') == 'ok']
            s[m] = em.nanmean(r[m] for r in scored)
            s[f'{m}_coverage'] = f'{len(scored)}/{len(applicable)}'
        for m in ['precision_at_k', 'hit_at_k', 'reciprocal_rank', 'recall_at_k', 'evidence_coverage',
                  'citation_ids_valid', 'cites_gold_passage', 'key_point_coverage']:
            s[m if m != 'reciprocal_rank' else 'mrr'] = em.nanmean(r.get(m, math.nan) for r in ok)
        s['behaviour_ok'] = f'{sum(bool(r.get("behaviour_ok")) for r in ok)}/{len(ok)}'
        s['behaviour_ok_rate'] = em.nanmean(float(bool(r.get('behaviour_ok'))) for r in ok)
        for part in ('retrieval_ms', 'generation_ms', 'total_ms'):
            st = em.latency_stats([r.get(part, math.nan) for r in ok])
            s[f'mean_{part}'] = st['mean']
            if part == 'total_ms':
                s['median_total_ms'], s['p95_total_ms'] = st['median'], st['p95']
        s['mean_prompt_tokens'] = em.nanmean(r.get('prompt_tokens') for r in ok)
        s['mean_completion_tokens'] = em.nanmean(r.get('completion_tokens') for r in ok)
        s['answers_with_invalid_citation_ids'] = sum(bool(r.get('invalid_citation_ids')) for r in ok)
        s['generations_reused'] = sum(bool(r.get('generation_reused')) for r in ok)
        out.append(s)
    return out


QUALITY_METRICS = ['faithfulness', 'factual_correctness', 'answer_relevancy', 'context_recall']


def quality_score(s):
    return em.nanmean(s[m] for m in QUALITY_METRICS)


def select_configuration(dev_summary, baseline='A_baseline_K10_depth30', min_gain=0.05, min_speedup=0.15):
    """Pre-declared selection rule (written before results were seen):
    1. A candidate must not handle fewer dev questions correctly (behaviour check) than the baseline.
    2. Its Ragas faithfulness and factual correctness must not drop by more than `min_gain`.
    3. It replaces the baseline if its quality score (mean of faithfulness, factual correctness,
       answer relevancy, context recall) is at least `min_gain` higher, OR if the quality is
       within `min_gain` and its median end-to-end latency is at least `min_speedup` lower.
    Otherwise the baseline is kept: with 9 dev questions, smaller differences are noise.
    """
    by_name = {s['config']: s for s in dev_summary}
    base = by_name[baseline]
    decisions, best, best_reason = [], baseline, 'baseline kept: no candidate met the pre-declared rule'
    best_quality = quality_score(base)
    for name, s in by_name.items():
        if name == baseline:
            continue
        q, bq = quality_score(s), quality_score(base)
        reasons = []
        if s['behaviour_ok_rate'] < base['behaviour_ok_rate']:
            reasons.append('fewer correct behaviours')
        for m in ('faithfulness', 'factual_correctness'):
            if s[m] < base[m] - min_gain:
                reasons.append(f'{m} drop {base[m] - s[m]:.3f}')
        faster = s['median_total_ms'] <= (1 - min_speedup) * base['median_total_ms']
        eligible = not reasons and (q >= bq + min_gain or (abs(q - bq) < min_gain and faster))
        decisions.append(dict(config=name, quality_score=q, baseline_quality_score=bq,
                              median_total_ms=s['median_total_ms'], baseline_median_total_ms=base['median_total_ms'],
                              eligible=eligible, rejected_because='; '.join(reasons) or (
                                  '' if eligible else 'gain below threshold and not clearly faster')))
        if eligible and (best == baseline or q > best_quality):
            best, best_quality = name, q
            best_reason = 'quality gain' if q >= bq + min_gain else 'equal quality, clearly faster'
    return best, best_reason, decisions


def stage_report():
    cases = load_cases('all')
    rows, passages = evaluate_rows(cases=cases)
    if not rows:
        raise SystemExit('No pipeline runs found. Run the generate stage first.')
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS_DIR / 'evaluation_results.csv', rows)
    write_csv(RESULTS_DIR / 'retrieved_passages.csv', passages)

    summary = summarise(rows, ['config', 'split'])
    summary += summarise(rows, ['config', 'split', 'expected_answerability'])
    write_csv(RESULTS_DIR / 'evaluation_summary.csv', summary)

    # Development comparison of all configurations (only complete configurations).
    dev_rows = [r for r in rows if r['split'] == 'dev']
    dev_summary = [s for s in summarise(dev_rows, ['config'])]
    n_dev = len([c for c in cases if c['split'] == 'dev'])
    # A configuration takes part in the selection only when all dev questions ran AND every
    # applicable Ragas metric was attempted (scored, undefined or failed; none still 'not_run').
    not_run = {r['config'] for r in dev_rows
               if any(r.get(f'{m}_status') == 'not_run' for m in RAGAS_METRICS)}
    complete = [s for s in dev_summary if s['questions'] == n_dev and s['config'] not in not_run]
    if not_run:
        print('Not yet fully scored (excluded from selection): ' + ', '.join(sorted(not_run)))
    comparison = []
    selected, reason, decisions = None, '', []
    if any(s['config'] == CONFIGS['A'][0] for s in complete):
        selected, reason, decisions = select_configuration(complete)
        dec = {d['config']: d for d in decisions}
        for s in complete:
            comparison.append(dict(stage='dev_selection', **s, quality_score=quality_score(s),
                                   selection_eligible=dec.get(s['config'], {}).get('eligible', 'baseline'),
                                   rejected_because=dec.get(s['config'], {}).get('rejected_because', ''),
                                   selected=s['config'] == selected))
    # Held-out validation: baseline vs selected.
    held = summarise([r for r in rows if r['split'] == 'held_out'], ['config'])
    for s in held:
        comparison.append(dict(stage='held_out_validation', **s, quality_score=quality_score(s),
                               selected=s['config'] == selected))
    if comparison:
        write_csv(RESULTS_DIR / 'configuration_comparison.csv', comparison)

    # Automatically detected failures (reviewed and explained in the report).
    failures = []
    for r in rows:
        if r.get('pipeline_error'):
            failures.append(dict(config=r['config'], question_id=r['question_id'], failure_type='pipeline_error',
                                 layer='system', evidence=r['pipeline_error']))
            continue
        checks = []
        if r['expected_answerability'] != 'unanswerable' and not r['hit_at_k']:
            checks.append(('gold_passage_not_retrieved', 'retrieval', f'expected {r["expected_chunk_ids"]}'))
        elif isinstance(r['first_relevant_rank'], int) and r['first_relevant_rank'] > 3:
            checks.append(('gold_passage_ranked_low', 'retrieval', f'first relevant rank {r["first_relevant_rank"]}'))
        if r['evidence_coverage'] == r['evidence_coverage'] and r['evidence_coverage'] < 1:
            checks.append(('incomplete_evidence', 'retrieval', f'evidence coverage {r["evidence_coverage"]:.2f}'))
        if not r['behaviour_ok']:
            checks.append(('behaviour_check_failed', 'generation', r['behaviour_note']))
        if r['invalid_citation_ids']:
            checks.append(('invalid_citation_id', 'generation', r['invalid_citation_ids']))
        if r['hit_at_k'] == 1 and r['cites_gold_passage'] == 0:
            checks.append(('gold_retrieved_but_not_cited', 'generation', f'cited {r["cited_ids"]}'))
        for m, thr in (('faithfulness', 0.7), ('factual_correctness', 0.5), ('context_recall', 0.5)):
            if r.get(f'{m}_status') == 'ok' and r[m] < thr:
                checks.append((f'low_{m}', 'judge', f'{m}={r[m]:.2f}'))
        if r.get('ragas_errors'):
            checks.append(('ragas_metric_failed', 'judge', r['ragas_errors'][:300]))
        if r['possible_generation_truncation']:
            checks.append(('possible_context_truncation', 'system', f'prompt tokens {r["prompt_tokens"]}'))
        for ftype, layer, ev in checks:
            failures.append(dict(config=r['config'], question_id=r['question_id'], category=r['category'],
                                 failure_type=ftype, layer=layer, evidence=ev, answer_excerpt=r['answer'][:400]))
    write_csv(RESULTS_DIR / 'failure_analysis.csv', failures or [dict(note='no failures detected')])

    judge_calls = read_jsonl(JUDGE_CALLS_FILE)
    settings = dict(
        generated_at=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        python=platform.python_version(), platform=platform.platform(),
        packages=package_versions(), ollama_version=ollama_version(),
        configurations={v[0]: v[1].as_dict() for v in CONFIGS.values()},
        judge=JUDGE, ragas_metrics=RAGAS_METRICS, metric_applicability=APPLICABLE,
        selection=dict(rule=select_configuration.__doc__.strip(), selected=selected, reason=reason,
                       quality_metrics=QUALITY_METRICS, decisions=decisions),
        dataset=dict(path=str(DATASET_PATH.relative_to(ROOT)), cases=len(cases),
                     dev=[c['id'] for c in cases if c['split'] == 'dev'],
                     held_out=[c['id'] for c in cases if c['split'] == 'held_out']),
        judge_calls=dict(total=len(judge_calls),
                         max_prompt_tokens=max((c['prompt_tokens'] or 0 for c in judge_calls), default=None),
                         suspected_truncations=sum(bool(c.get('suspected_truncation')) for c in judge_calls),
                         finish_reason_length=sum(c.get('finish_reason') == 'length' for c in judge_calls)),
        privacy=dict(RAGAS_DO_NOT_TRACK=os.environ.get('RAGAS_DO_NOT_TRACK'),
                     HF_HUB_OFFLINE=os.environ.get('HF_HUB_OFFLINE'),
                     judge_endpoint=JUDGE['base_url']),
    )
    (RESULTS_DIR / 'evaluation_settings.json').write_text(json.dumps(settings, indent=2, ensure_ascii=False),
                                                          encoding='utf-8')
    print(f'Wrote results for {len(rows)} config/question rows to {RESULTS_DIR.relative_to(ROOT)}')
    print(f'Selected configuration on dev: {selected} ({reason})')
    for s in summarise(rows, ['config', 'split']):
        print(f"{s['config']:24} {s['split']:9} n={s['questions']:2} faith={s['faithfulness']:.3f} "
              f"fc={s['factual_correctness']:.3f} rel={s['answer_relevancy']:.3f} cp={s['context_precision']:.3f} "
              f"cr={s['context_recall']:.3f} hit={s['hit_at_k']:.2f} mrr={s['mrr']:.3f} behav={s['behaviour_ok']} "
              f"median={s['median_total_ms'] / 1000:.1f}s")


def ollama_version():
    try:
        import httpx
        return httpx.get('http://localhost:11434/api/version', timeout=5).json().get('version')
    except Exception as exc:
        return f'unavailable: {exc}'


# ============================================================================ CLI

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['generate', 'ragas', 'report'])
    parser.add_argument('--configs', default='A', help='comma-separated keys from: ' + ','.join(CONFIGS))
    parser.add_argument('--split', default='all', choices=['dev', 'held_out', 'all'])
    parser.add_argument('--limit', type=int, help='only the first N questions (smoke test)')
    parser.add_argument('--ids', help='comma-separated question IDs')
    parser.add_argument('--metrics', help='comma-separated subset of Ragas metrics')
    parser.add_argument('--num-gpu', type=int, help='Ollama num_gpu for generation; 0 = CPU fallback')
    parser.add_argument('--dry-run', action='store_true', help='ragas: only list cache reuse and pending jobs')
    parser.add_argument('--min-free-gb', type=float, default=1.5,
                        help='ragas: stop gracefully when available RAM drops below this (GB)')
    args = parser.parse_args()

    if args.stage == 'report':
        stage_report()
        return
    cases = load_cases(args.split, args.limit, args.ids.split(',') if args.ids else None)
    keys = parse_configs(args.configs)
    if args.stage == 'generate':
        stage_generate(keys, cases, args.num_gpu)
    else:
        stage_ragas(keys, cases, args.metrics.split(',') if args.metrics else None,
                    dry_run=args.dry_run, min_free_gb=args.min_free_gb)


if __name__ == '__main__':
    main()
