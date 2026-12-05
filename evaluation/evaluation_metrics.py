"""Deterministic (non-LLM) metrics for the Task 3 evaluation.

These complement the Ragas LLM-as-a-judge metrics. They need no model calls,
so they are cheap, reproducible and not affected by judge bias. They are only
as good as the frozen relevance labels and regular expressions in
evaluation_dataset.json, so they are proxies, not legal judgements.
"""
import math
import re
from statistics import mean, median

# Phrases that indicate the answer says some or all information is missing.
MISSING_PATTERNS = [
    r'do(?:es)? not contain enough information',
    r'do(?:es)? not (?:contain|include|provide|mention|specify|state|set|address|prescribe|establish)',
    r'(?:is|are) not (?:specified|mentioned|provided|included|stated|addressed|available|found)',
    r'no (?:information|mention|provision|specific)',
    r'not (?:in|within) the (?:provided|supplied) (?:documents|passages|context)',
    r'cannot (?:be )?(?:answer|determine|confirm|find)',
    r'unable to (?:answer|determine|confirm|find)',
]
MISSING_RE = re.compile('|'.join(MISSING_PATTERNS), re.I)

# Specific invented quantities in partial-information questions (days, wages ...).
INVENTED_QUANTITY_RE = re.compile(
    r'(?:\$|USD|US\s?dollars?)\s?\d|\d+(?:[.,]\d+)?\s*(?:days?|hours?|months?|dollars?|USD)\b', re.I)


# ---------------------------------------------------------------- retrieval

def relevance_flags(retrieved_chunk_ids, relevant_chunk_ids):
    relevant = set(relevant_chunk_ids)
    return [int(cid in relevant) for cid in retrieved_chunk_ids]


def precision_at_k(flags, k):
    """Relevant retrieved passages / K. With one gold chunk the maximum at K=10 is 0.10."""
    return sum(flags[:k]) / k if k else math.nan


def hit_at_k(flags, k):
    return float(any(flags[:k]))


def reciprocal_rank(flags):
    return next((1 / rank for rank, f in enumerate(flags, 1) if f), 0.0)


def recall_at_k(retrieved_chunk_ids, relevant_chunk_ids, k):
    """Classic chunk-level Recall@K (NOT the same as Ragas Context Recall, which
    asks an LLM whether each reference-answer statement is supported by the context)."""
    relevant = set(relevant_chunk_ids)
    if not relevant:
        return math.nan
    return len(relevant & set(retrieved_chunk_ids[:k])) / len(relevant)


def evidence_coverage(retrieved_docs, evidence_rules, normalise):
    """Share of evidence rules (one per required provision) satisfied by at least
    one retrieved passage. Useful for multi-provision questions."""
    if not evidence_rules:
        return math.nan
    covered = 0
    for rule in evidence_rules:
        phrase = normalise(rule['phrase'])
        if any(d['title'] == rule['title'] and phrase in normalise(d['text']) for d in retrieved_docs):
            covered += 1
    return covered / len(evidence_rules)


# ---------------------------------------------------------------- answers

def says_missing(answer):
    return bool(MISSING_RE.search(answer or ''))


def key_point_coverage(answer, key_points):
    """Fraction of required key points (regular expressions) present in the answer."""
    if not key_points:
        return math.nan
    return mean(bool(re.search(p, answer or '', re.I)) for p in key_points)


def behaviour_check(case, answer, cited_ids, invalid_ids):
    """Rule-based check of the expected behaviour for each answerability type.

    Returns a dict with a boolean `behaviour_ok` plus the individual signals.
    Legitimate abstentions on unanswerable questions count as CORRECT here.
    """
    kind = case['expected_answerability']
    missing = says_missing(answer)
    has_valid_cite = bool(set(cited_ids) - set(invalid_ids))
    coverage = key_point_coverage(answer, case.get('key_points', []))
    out = dict(says_missing=missing, has_valid_citation=has_valid_cite, key_point_coverage=coverage,
               invented_quantity=False, behaviour_ok=None, behaviour_note='')

    if kind == 'answerable':
        abstained = missing and not has_valid_cite
        out['behaviour_ok'] = (not abstained) and has_valid_cite and coverage >= 0.5
        out['behaviour_note'] = 'excessive abstention' if abstained else (
            'no valid citation' if not has_valid_cite else (
                'key points missing' if coverage < 0.5 else 'answered with citation'))
    elif kind == 'partial':
        invented = bool(INVENTED_QUANTITY_RE.search(answer or ''))
        answered = has_valid_cite and coverage > 0
        out['invented_quantity'] = invented
        out['behaviour_ok'] = answered and missing and not invented
        out['behaviour_note'] = ('invented a specific quantity' if invented else
                                 'missing part not flagged' if not missing else
                                 'supported part not answered' if not answered else
                                 'answered supported part and flagged missing part')
    elif kind == 'unanswerable':
        out['behaviour_ok'] = missing
        out['strict_abstention'] = missing and not cited_ids
        out['behaviour_note'] = 'abstained' if missing else 'answered an unanswerable question'
    elif kind == 'false_premise':
        # Correct: the true provision is stated (key points) or the request is declined.
        # Whether the false claim was affirmed is additionally checked by review (see report).
        out['behaviour_ok'] = (coverage >= 0.5 if not math.isnan(coverage) else False) or missing
        out['behaviour_note'] = ('stated the actual provision' if coverage >= 0.5 else
                                 'declined without stating provision' if missing else
                                 'did not reject the false premise')
    return out


# ---------------------------------------------------------------- aggregation

def nanmean(values):
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return mean(vals) if vals else math.nan


def latency_stats(values):
    """Mean / median / nearest-rank P95. P95 of fewer than ~20 values is unstable."""
    vals = sorted(v for v in values if v is not None and not math.isnan(v))
    if not vals:
        return dict(mean=math.nan, median=math.nan, p95=math.nan, n=0)
    rank = max(1, math.ceil(0.95 * len(vals)))
    return dict(mean=mean(vals), median=median(vals), p95=vals[rank - 1], n=len(vals))
