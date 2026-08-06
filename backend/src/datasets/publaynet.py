"""
PubLayNet adapter (paper: "DocLayNet / PubLayNet for layout pretraining").

Same COCO-style annotation format as DocLayNet, so this simply reuses
DocLayNetAdapter's parsing logic with PubLayNet's category set.
See https://github.com/ibm-aur-nlp/PubLayNet.
"""
from __future__ import annotations

from datasets.doclaynet import DocLayNetAdapter

PUBLAYNET_CATEGORIES = ["Text", "Title", "List", "Table", "Figure"]


class PubLayNetAdapter(DocLayNetAdapter):
    """Identical COCO-format parsing to DocLayNet; kept as a distinct class
    (rather than a raw alias) so callers/config can name the dataset
    explicitly and so category-set differences don't get silently confused."""
