"""
Metrics for the paper's Experiments section:
  - node/edge classification F1 (DLA metric, against DocLayNet/PubLayNet
    or human-annotated cross-reference labels)
  - QA/extraction accuracy (exact-match + token-F1), split overall vs.
    cross-page-only (the paper's headline number)
  - compute/latency comparison against Docopilot and flat-chunk RAG
    baselines (paper's efficiency claim)
  - graph quality: precision/recall of distilled edges against
    human-annotated cross-references (paper's "does the distilled
    topology align with human-annotated cross-references?" experiment)
"""
from __future__ import annotations

import re
import string
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass

from datasets.base import QAExample


# ---------------------------------------------------------------------------
# QA / extraction accuracy
# ---------------------------------------------------------------------------
def _normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(_normalize(prediction) == _normalize(gold))


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = _normalize(prediction).split()
    gold_tokens = _normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


@dataclass
class QAScore:
    exact_match: float
    token_f1: float


def score_qa_predictions(examples: list[QAExample], predictions: list[str]) -> dict[str, float]:
    """Returns overall EM/F1 and cross-page-subset EM/F1 - report both;
    the gap between them IS the paper's core empirical claim."""
    if len(examples) != len(predictions):
        raise ValueError("examples and predictions must be the same length and aligned by index")

    per_example = [
        QAScore(exact_match=exact_match(pred, ex.answer), token_f1=token_f1(pred, ex.answer))
        for ex, pred in zip(examples, predictions)
    ]

    def _aggregate(scores: list[QAScore]) -> dict[str, float]:
        if not scores:
            return {"exact_match": 0.0, "token_f1": 0.0, "count": 0}
        return {
            "exact_match": sum(s.exact_match for s in scores) / len(scores),
            "token_f1": sum(s.token_f1 for s in scores) / len(scores),
            "count": len(scores),
        }

    cross_page_scores = [s for s, ex in zip(per_example, examples) if ex.is_cross_page]

    return {
        "overall": _aggregate(per_example),
        "cross_page": _aggregate(cross_page_scores),
    }


# ---------------------------------------------------------------------------
# Node / edge classification F1 (DLA metric)
# ---------------------------------------------------------------------------
def classification_f1(predicted_labels: list[str], gold_labels: list[str]) -> dict[str, float]:
    """Micro-averaged precision/recall/F1 over label matches at matched
    (already-aligned, e.g. via IoU-matched bboxes) prediction/gold pairs."""
    if len(predicted_labels) != len(gold_labels):
        raise ValueError("predicted_labels and gold_labels must be aligned and equal length")

    correct = sum(p == g for p, g in zip(predicted_labels, gold_labels))
    total = len(gold_labels) or 1

    accuracy = correct / total
    return {"accuracy": accuracy, "count": total}


def edge_precision_recall(predicted_edges: set[tuple[str, str]], gold_edges: set[tuple[str, str]]) -> dict[str, float]:
    """Precision/recall of predicted (source_id, target_id) edges against
    human-annotated cross-reference edges - the paper's graph-quality
    experiment for the distilled topology."""
    if not predicted_edges and not gold_edges:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}

    true_positives = len(predicted_edges & gold_edges)
    precision = true_positives / len(predicted_edges) if predicted_edges else 0.0
    recall = true_positives / len(gold_edges) if gold_edges else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


# ---------------------------------------------------------------------------
# Compute / latency
# ---------------------------------------------------------------------------
@dataclass
class LatencyResult:
    label: str
    seconds: float


@contextmanager
def measure_latency(label: str, results: list[LatencyResult]):
    """Usage:
        results = []
        with measure_latency("student_gnn_inference", results):
            run_inference(...)
    Appends one LatencyResult per `with` block so a full experiment run
    accumulates a comparable set of timings (student GNN vs. Docopilot vs.
    flat-chunk RAG) in one list.
    """
    start = time.perf_counter()
    yield
    results.append(LatencyResult(label=label, seconds=time.perf_counter() - start))
