"""Central configuration for the Human Rights RAG application.

Every setting that the Task 1-3 experiments tuned lives here, so the Streamlit
app, src/generation/rag_chain.py and the evaluation scripts all use the same values.
Change a value here (or pass a modified copy with dataclasses.replace) instead
of editing numbers inside the pipeline code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Repository root (this file is src/core/rag_config.py). Used for files that must stay at
# fixed project-level locations, such as the monitoring log.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RAGSettings:
    """Evaluated pipeline configuration.

    Do not add, remove or rename fields: evaluation/evaluate_application.py hashes as_dict()
    into its Task 3 cache keys, so any field change orphans the cached historical runs.
    Put new constants at module level instead (see RRF_K).
    """

    # --- Retrieval (Task 1, re-checked in Task 3) ---
    retrieval_method: str = 'hybrid'   # dense + BM25 fused with Reciprocal Rank Fusion
    top_k: int = 10                    # passages sent to the LLM
    fetch_k: int = 30                  # candidate depth per retriever before RRF fusion
    rerank: bool = False               # cross-encoder reranking (disabled after Task 1)

    # --- Index (informational: ./chroma_db was built with these values) ---
    persist_directory: str = './chroma_db'
    embedding_model: str = 'all-MiniLM-L6-v2'
    chunk_size: int = 1500
    chunk_overlap: int = 300

    # --- Generation (Task 2) ---
    model_name: str = 'qwen2.5-coder:7b'
    prompt_strategy: str = 'strict_json'
    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 8192                # Ollama context window (tokens)
    num_predict: int = 512             # maximum answer length (tokens)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# Settings used by the application. Task 3 compared K=5/8/10 and candidate depth 20/30/50
# end-to-end with Ragas; no alternative met the pre-declared selection rule (K=5 and depth 50
# handled fewer questions correctly, K=8 and depth 20 lost faithfulness / factual correctness),
# and a retrieval-only held-out check agreed, so the Task 1/2 values were kept.
# See evaluation/results/evaluation_report.md and configuration_comparison.csv.
DEFAULT_SETTINGS = RAGSettings()

# Reciprocal Rank Fusion constant: score = sum(1 / (RRF_K + rank)). Used in Tasks 1-3.
RRF_K = 60

# Fixed abstention sentence shared by the prompt, the app and the evaluation.
ABSTENTION_MESSAGE = (
    'The provided documents do not contain enough information to answer this question.'
)
