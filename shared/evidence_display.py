"""Keep irrelevant or unverified document passages out of answer evidence."""

from __future__ import annotations

import re
from typing import Any


_EVIDENCE_TAG_SUFFIX = re.compile(r"\s*\[EVID:\s*E[1-9][0-9]{0,2}\]\s*$", re.IGNORECASE)
_NOT_RELEVANT_PREFIX = re.compile(r"^not\s+relevant\b", re.IGNORECASE)


def filter_relevant_document_analyses(analyses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop explicit negative relevance findings before answer synthesis/UI traces."""
    visible = []
    for item in analyses or []:
        if not isinstance(item, dict):
            continue
        analysis = _EVIDENCE_TAG_SUFFIX.sub("", str(item.get("analysis") or "")).strip()
        if analysis and not _NOT_RELEVANT_PREFIX.match(analysis):
            visible.append(item)
    return visible


def filter_verified_document_chunks(
    chunks: list[Any],
    verified_references: list[dict[str, Any]],
    *,
    source_mode: str,
) -> list[Any]:
    """Expose only chunks whose evidence IDs were verified and cited in the answer.

    A web-only answer never carries document chunks, even if an upstream
    router accidentally left stale retrieval results in graph state.
    """
    if str(source_mode or "").strip().lower() == "web":
        return []

    verified_ids = {
        str(reference.get("evidence_id") or "").strip().upper()
        for reference in verified_references or []
        if isinstance(reference, dict)
    }
    verified_ids.discard("")
    if not verified_ids:
        return []

    result = []
    for chunk in chunks or []:
        evidence_id = (
            chunk.get("evidence_id")
            if isinstance(chunk, dict)
            else getattr(chunk, "evidence_id", "")
        )
        if str(evidence_id or "").strip().upper() in verified_ids:
            result.append(chunk)
    return result
