from __future__ import annotations

import pytest

from retrieval import rag_pipeline
from shared.multimodal_extractor import DocumentSection, ExtractionResult


class FakeOpenSearch:
    def __init__(self, response):
        self.response = response
        self.bulk_calls = []

    def bulk(self, **kwargs):
        self.bulk_calls.append(kwargs)
        return self.response


def _patch_ingest_prerequisites(monkeypatch, client):
    import shared.multimodal_extractor as extractor
    import shared.rate_limit as rate_limit
    import shared.upload_security as upload_security

    monkeypatch.setattr(upload_security, "validate_document_upload", lambda *_args: None)
    monkeypatch.setattr(rate_limit.owner_rate_limiter, "enforce", lambda *_args, **_kwargs: None)
    async def extract(*_args, **_kwargs):
        return ExtractionResult(sections=[
            DocumentSection(
                text="The uploaded policy states the retention period is seven years.",
                page_no=1,
                modality="text",
                section="body",
            )
        ])
    monkeypatch.setattr(extractor, "extract_multimodal_sections", extract)
    monkeypatch.setattr(rag_pipeline, "build_opensearch_client", lambda: client)
    monkeypatch.setattr(rag_pipeline, "ensure_opensearch_index", lambda *_args, **_kwargs: None)
    async def run_direct(func, *args, **kwargs):
        return func(*args, **kwargs)
    monkeypatch.setattr(rag_pipeline, "_to_thread_with_retry", run_direct)


@pytest.mark.asyncio
async def test_partial_bulk_ingest_compensates_by_deleting_same_owner_document(monkeypatch):
    client = FakeOpenSearch({
        "errors": True,
        "items": [
            {"index": {"_id": "doc-partial:1", "status": 201}},
            {"index": {"_id": "doc-partial:2", "error": {"type": "mapper_parsing_exception"}}},
        ],
    })
    _patch_ingest_prerequisites(monkeypatch, client)
    cleanup_calls = []
    async def delete_document(document_id, **kwargs):
        cleanup_calls.append((document_id, kwargs))
        return 1
    monkeypatch.setattr(rag_pipeline, "delete_document", delete_document)

    with pytest.raises(RuntimeError, match="partial document cleanup was attempted"):
        await rag_pipeline.ingest_document(
            b"synthetic document bytes",
            source_name="policy.txt",
            tenant_schema="client_docs",
            platform_tenant_id="evidenceflow",
            owner_scope="a" * 64,
            document_id="doc-partial",
        )

    assert len(client.bulk_calls) == 1
    assert cleanup_calls == [(
        "doc-partial",
        {
            "tenant_schema": "client_docs",
            "platform_tenant_id": "evidenceflow",
            "owner_scope": "a" * 64,
        },
    )]


@pytest.mark.asyncio
async def test_partial_bulk_cleanup_failure_does_not_hide_primary_ingest_failure(monkeypatch, caplog):
    client = FakeOpenSearch({
        "errors": True,
        "items": [
            {"index": {"_id": "doc-cleanup-failed:1", "error": {"type": "rejected_execution_exception"}}},
        ],
    })
    _patch_ingest_prerequisites(monkeypatch, client)
    async def fail_cleanup(*_args, **_kwargs):
        raise RuntimeError("sensitive backend detail")
    monkeypatch.setattr(rag_pipeline, "delete_document", fail_cleanup)

    with pytest.raises(RuntimeError, match="partial document cleanup was attempted") as error:
        await rag_pipeline.ingest_document(
            b"synthetic document bytes",
            source_name="policy.txt",
            tenant_schema="client_docs",
            platform_tenant_id="evidenceflow",
            owner_scope="b" * 64,
            document_id="doc-cleanup-failed",
        )

    assert "sensitive backend detail" not in str(error.value)
    assert "sensitive backend detail" not in caplog.text
    assert "RuntimeError" in caplog.text
