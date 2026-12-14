"""Aggregate human-reviewed scores; no fabricated automatic ground truth."""
import argparse
import csv
from pathlib import Path
from statistics import mean


def read(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(); p.add_argument('run_folder',type=Path); a=p.parse_args()
    folder=a.run_folder
    review=read(folder/'prompt_review.csv'); results=read(folder/'prompt_results.csv')
    byid={r['answer_id']:r for r in results}
    if len(review)!=len(byid) or len({r['answer_id'] for r in review})!=len(review) or set(byid)!={r['answer_id'] for r in review}:raise SystemExit('Review IDs do not match results.')
    fields=['correctness_0_2','groundedness_0_2','completeness_0_2','missing_handling_0_2','hallucination_0_1','citation_quality_0_2']
    for r in review:
        for f in fields:
            try:v=int(r[f])
            except (ValueError,TypeError):raise SystemExit(f'Fill {f} for {r["answer_id"]} first.')
            if v not in (range(2) if f=='hallucination_0_1' else range(3)):raise SystemExit(f'Invalid score: {r["answer_id"]}, {f}')
            r[f]=v
    summary=[]
    for s in dict.fromkeys(r['strategy'] for r in results):
        rs=[r for r in review if byid[r['answer_id']]['strategy']==s]
        missing=[r for r in rs if byid[r['answer_id']]['category'] in ('empty','wrong_source','partial','injection')]
        summary.append(dict(strategy=s,tests=len(rs),hallucination_rate=mean(r['hallucination_0_1'] for r in rs),
                            groundedness=mean(r['groundedness_0_2'] for r in rs),correctness=mean(r['correctness_0_2'] for r in rs),
                            completeness=mean(r['completeness_0_2'] for r in rs),missing_handling=mean(r['missing_handling_0_2'] for r in missing),
                            citation_quality=mean(r['citation_quality_0_2'] for r in rs),mean_latency_ms=mean(float(byid[r['answer_id']]['latency_ms']) for r in rs)))
    summary.sort(key=lambda r:(r['hallucination_rate'],-r['groundedness'],-r['correctness'],-r['missing_handling'],-r['completeness'],-r['citation_quality'],r['mean_latency_ms']))
    with open(folder/'prompt_final_summary.csv','w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader();w.writerows(summary)
    print('Best under declared priorities:',summary[0]); print('Saved prompt_final_summary.csv')

if __name__=='__main__':main()
