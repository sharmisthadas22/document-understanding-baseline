"""
DocLayNet adapter (paper: "DocLayNet / PubLayNet for layout pretraining").

DocLayNet ships as COCO-style JSON annotations + page images. This adapter
only handles the file-format translation into LayoutExample; download/
licensing is on you - see https://github.com/DS4SD/DocLayNet.
"""
from __future__ import annotations

import json
import os
from typing import Iterator

from datasets.base import DatasetAdapter, LayoutExample

# DocLayNet's 11 category names, kept here since they double as our node
# label set for layout-pretraining node classification.
DOCLAYNET_CATEGORIES = [
    "Caption", "Footnote", "Formula", "List-item", "Page-footer",
    "Page-header", "Picture", "Section-header", "Table", "Text", "Title",
]


class DocLayNetAdapter(DatasetAdapter):
    def __init__(self, coco_annotations_path: str, images_dir: str):
        self.images_dir = images_dir
        with open(coco_annotations_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        self._categories = {c["id"]: c["name"] for c in coco["categories"]}
        self._images = {img["id"]: img for img in coco["images"]}

        annotations_by_image: dict[int, list[dict]] = {}
        for ann in coco["annotations"]:
            annotations_by_image.setdefault(ann["image_id"], []).append(ann)
        self._annotations_by_image = annotations_by_image

    def __len__(self) -> int:
        return len(self._images)

    def __iter__(self) -> Iterator[LayoutExample]:
        for image_id, image_meta in self._images.items():
            node_labels = []
            for ann in self._annotations_by_image.get(image_id, []):
                x, y, w, h = ann["bbox"]
                node_labels.append(
                    {
                        "bbox": (x, y, x + w, y + h),
                        "label": self._categories[ann["category_id"]],
                    }
                )

            yield LayoutExample(
                image_path=os.path.join(self.images_dir, image_meta["file_name"]),
                node_labels=node_labels,
                edge_labels=[],  # DocLayNet has no relation annotations; edges stay heuristic/distilled-only for this dataset
            )
