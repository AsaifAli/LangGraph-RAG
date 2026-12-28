from shared.evidence_display import (
    filter_relevant_document_analyses,
    filter_verified_document_chunks,
)


def test_not_relevant_document_findings_are_removed_before_synthesis():
    analyses = [
        {"evidence_id": "E1", "analysis": "Not relevant. [EVID: E1]"},
        {"evidence_id": "E2", "analysis": "The contract term is 30 days. [EVID: E2]"},
    ]

    assert filter_relevant_document_analyses(analyses) == [analyses[1]]


def test_document_evidence_is_hidden_when_no_citation_was_verified():
    chunks = [{"evidence_id": "E1", "content": "Unrelated quotation"}]

    assert filter_verified_document_chunks(
        chunks,
        [],
        source_mode="both",
    ) == []


def test_only_verified_and_cited_document_chunks_are_exposed():
    chunks = [
        {"evidence_id": "E1", "content": "Verified policy excerpt"},
        {"evidence_id": "E2", "content": "Retrieved but uncited excerpt"},
    ]

    visible = filter_verified_document_chunks(
        chunks,
        [{"evidence_id": "E1"}],
        source_mode="documents",
    )

    assert visible == [chunks[0]]


def test_web_only_answer_never_exposes_document_chunks():
    chunks = [{"evidence_id": "E1", "content": "Unrelated quotation"}]

    assert filter_verified_document_chunks(
        chunks,
        [{"evidence_id": "E1"}],
        source_mode="web",
    ) == []
