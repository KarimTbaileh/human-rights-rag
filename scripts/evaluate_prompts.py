"""Paired prompt evaluation on frozen, actual retrieval results; manual scoring is separate."""
import argparse
import csv
import json
import random
import re
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter

from langchain_ollama import ChatOllama
from src.generation.prompt_strategies import STRATEGIES, build_prompt, format_context


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def load_cases(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cases', default=str(Path(__file__).resolve().parents[1] / 'prompt_cases.json'))
    p.add_argument('--model', default='qwen2.5-coder:7b')
    p.add_argument('--num-ctx', type=int, default=16384)
    p.add_argument('--repeat', type=int, default=1)
    a = p.parse_args()
    if a.repeat < 1: p.error('--repeat must be positive')
    cases = load_cases(a.cases)
    out = Path('prompt_runs') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    (out/'cases.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding='utf-8')
    (out/'settings.json').write_text(json.dumps(vars(a), indent=2), encoding='utf-8')
    llm = ChatOllama(model=a.model, temperature=0, seed=42, num_ctx=a.num_ctx, num_predict=512)
    # Warm up outside measurements.
    llm.invoke('Reply with OK.')
    rows, review, mapping = [], [], []
    rng = random.Random(42)
    jobs = [(case, strategy, rep) for rep in range(1,a.repeat+1) for case in cases for strategy in STRATEGIES]
    rng.shuffle(jobs)
    for i, (case, strategy, rep) in enumerate(jobs, 1):
        ctx = format_context(case['sources'], strategy)
        prompt = build_prompt(strategy)
        # Preserve actual system/human roles, including the single-human baseline.
        messages = prompt.format_messages(context=ctx, question=case['question'])
        start = perf_counter()
        response = llm.invoke(messages)
        ms = (perf_counter()-start)*1000
        answer = response.content
        if not isinstance(answer, str): answer = json.dumps(answer, ensure_ascii=False)
        cites = sorted(set(re.findall(r'\[(S\d+)\]', answer)))
        ids = {s['id'] for s in case['sources']}
        meta = response.response_metadata or {}
        row = dict(answer_id=f'A{i:03d}', case_id=case['id'], category=case['category'], strategy=strategy, repetition=rep,
                   question=case['question'], answer=answer, latency_ms=round(ms,2), cited_ids=' '.join(cites),
                   invalid_citation_ids=' '.join(sorted(set(cites)-ids)), input_tokens=meta.get('prompt_eval_count',''),
                   output_tokens=meta.get('eval_count',''), done_reason=meta.get('done_reason',''))
        rows.append(row)
        review.append(dict(answer_id=row['answer_id'], case_id=case['id'], question=case['question'], answer=answer,
                           reference_context=json.dumps(case['sources'],ensure_ascii=False), review_target=case['review_target'],
                           correctness_0_2='', groundedness_0_2='', completeness_0_2='', missing_handling_0_2='',
                           hallucination_0_1='', citation_quality_0_2='', notes=''))
        mapping.append(dict(answer_id=row['answer_id'],strategy=strategy))
        write_csv(out/'prompt_results.csv',rows)
        write_csv(out/'prompt_review.csv',review)
        write_csv(out/'answer_mapping.csv',mapping)
        print(f'[{i}/{len(jobs)}] {case["id"]} {strategy}: {ms:.0f} ms',flush=True)
    summary=[]
    for s in STRATEGIES:
        rs=[r for r in rows if r['strategy']==s]
        summary.append(dict(strategy=s, tests=len(rs), mean_latency_ms=round(mean(r['latency_ms'] for r in rs),2),
                            citation_presence_rate=mean(bool(r['cited_ids']) for r in rs),
                            invalid_citation_answer_rate=mean(bool(r['invalid_citation_ids']) for r in rs),
                            length_stop_count=sum(r['done_reason']=='length' for r in rs)))
    write_csv(out/'prompt_auto_summary.csv',summary)
    print(f'\nSaved to {out}. Automatic indicators are NOT factual accuracy. Complete prompt_review.csv, then run summarize_prompt_review.py.')

if __name__=='__main__': main()
