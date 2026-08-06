"""Common interface for every dataset adapter, so eval/metrics.py and the
training loops don't need per-dataset special-casing."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class LayoutExample:
    """One DocLayNet/PubLayNet-style example: an image + ground-truth
    node/edge labels, for layout pretraining and node/edge classification
    F1 (paper's DLA metric)."""

    image_path: str
    node_labels: list[dict] = field(default_factory=list)  # [{bbox, label}, ...]
    edge_labels: list[dict] = field(default_factory=list)  # [{source, target, relation}, ...] where annotated


@dataclass
class QAExample:
    """One FinQA/TAT-DQA/custom multi-page QA example."""

    document_id: str
    document_path: str
    question: str
    answer: str
    is_cross_page: bool = False  # paper's key eval split: cross-page vs. overall accuracy
    supporting_page_numbers: list[int] = field(default_factory=list)


class DatasetAdapter(ABC):
    @abstractmethod
    def __iter__(self) -> Iterator[Any]:
        raise NotImplementedError

    @abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError
