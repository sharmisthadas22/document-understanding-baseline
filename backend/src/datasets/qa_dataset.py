"""
Downstream QA/extraction dataset adapter (paper: "FinQA, TAT-DQA, or a
custom multi-page contract/10-K QA set for downstream eval - you'd likely
need to construct or extend one - that's often expected and even a
contribution in itself").

`is_cross_page` is the critical field: the paper's headline experiment is
accuracy on the cross-page QA subset specifically, since that's the failure
mode flat-chunk RAG baselines exhibit and graph retrieval targets.
"""
from __future__ import annotations

import json
from typing import Iterator

from datasets.base import DatasetAdapter, QAExample


class JSONQADataset(DatasetAdapter):
    """Generic loader for a QA set stored as a JSON list of records shaped
    like QAExample's fields. Use this directly for FinQA/TAT-DQA once
    they're converted to this schema, or for a custom-constructed
    multi-page contract/10-K QA set (paper explicitly expects you may need
    to build one - building the converter for a specific source dataset's
    native format is the next step here, not this generic loader)."""

    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)

        self._examples = [
            QAExample(
                document_id=r["document_id"],
                document_path=r["document_path"],
                question=r["question"],
                answer=r["answer"],
                is_cross_page=r.get("is_cross_page", False),
                supporting_page_numbers=r.get("supporting_page_numbers", []),
            )
            for r in records
        ]

    def __len__(self) -> int:
        return len(self._examples)

    def __iter__(self) -> Iterator[QAExample]:
        return iter(self._examples)

    def cross_page_subset(self) -> list[QAExample]:
        """The paper's headline eval split - accuracy here is the number
        reviewers will look for (paper's Experiments section)."""
        return [ex for ex in self._examples if ex.is_cross_page]
