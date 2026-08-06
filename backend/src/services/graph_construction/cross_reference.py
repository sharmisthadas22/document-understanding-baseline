"""
Cross-reference edge detection (paper 3.1): "see Table 4", "as defined in
Section 2.1", "Figure 7 shows...". The paper calls this out explicitly as
the actual novelty relative to prior graph-DLA work, which only has
proximity/hierarchy edges.

Regex-based for now (fast, precise on the common citation phrasings
academic/technical/legal documents use); a NER-based pass can be added
later as a second detector feeding the same resolve_cross_references API
without changing callers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Captures phrases like "Table 4", "Fig. 7", "Section 2.1", "footnote 3".
_REFERENT_PATTERN = re.compile(
    r"\b(Table|Fig(?:ure)?|Section|Sec\.|Footnote|Appendix|Equation|Eq\.)\s*\.?\s*(\d+(?:\.\d+)*)",
    re.IGNORECASE,
)

_TRIGGER_PHRASES = (
    "see", "as defined in", "as shown in", "refer to", "shown in",
    "described in", "defined in", "per",
)


@dataclass
class CrossReferenceMention:
    """A raw regex hit in an element's text, before resolution to a node."""

    source_element_id: str
    referent_type: str   # normalized: "table" | "figure" | "section" | "footnote" | "appendix" | "equation"
    referent_number: str  # e.g. "4", "2.1"
    matched_text: str


_TYPE_NORMALIZATION = {
    "table": "table",
    "fig": "figure",
    "figure": "figure",
    "section": "section",
    "sec": "section",
    "footnote": "footnote",
    "appendix": "appendix",
    "equation": "equation",
    "eq": "equation",
}


def find_cross_reference_mentions(element_id: str, text: str) -> list[CrossReferenceMention]:
    """Scan one element's text for cross-reference phrases."""
    if not text:
        return []

    mentions = []
    for match in _REFERENT_PATTERN.finditer(text):
        raw_type = match.group(1).lower().rstrip(".")
        referent_type = _TYPE_NORMALIZATION.get(raw_type)
        if referent_type is None:
            continue

        mentions.append(
            CrossReferenceMention(
                source_element_id=element_id,
                referent_type=referent_type,
                referent_number=match.group(2),
                matched_text=match.group(0),
            )
        )

    return mentions


def resolve_cross_references(
    mentions: list[CrossReferenceMention],
    caption_index: dict[tuple[str, str], str],
) -> list[tuple[str, str]]:
    """Resolve mentions to (source_node_id, target_node_id) pairs.

    caption_index maps (referent_type, referent_number) -> node_id, built
    from caption text during edge_builder's table/figure caption pass
    (e.g. a caption node with text "Table 4: ..." registers
    ("table", "4") -> that caption's node id). Mentions with no matching
    caption are dropped rather than guessed.
    """
    resolved = []
    for mention in mentions:
        key = (mention.referent_type, mention.referent_number)
        target_node_id = caption_index.get(key)
        if target_node_id is not None:
            resolved.append((mention.source_element_id, target_node_id))

    return resolved


_CAPTION_LABEL_PATTERN = re.compile(
    r"^\s*(Table|Fig(?:ure)?)\s*\.?\s*(\d+(?:\.\d+)*)", re.IGNORECASE
)


def index_caption(node_id: str, caption_text: str) -> tuple[str, str] | None:
    """Given a caption node's text ("Table 4: Ablation results..."),
    extract its (referent_type, referent_number) key for caption_index."""
    match = _CAPTION_LABEL_PATTERN.match(caption_text or "")
    if not match:
        return None

    raw_type = match.group(1).lower().rstrip(".")
    referent_type = _TYPE_NORMALIZATION.get(raw_type)
    if referent_type is None:
        return None

    return referent_type, match.group(2)
