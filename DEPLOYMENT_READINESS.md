# EvidenceFlow API deployment readiness

## Deployment topology

EvidenceFlow is a FastAPI service deployed on the existing Render web service, evidenceflow-langgraph, defined in render.yaml. The service is API-only: the Render image does not build or serve a React or Streamlit application.

Hosted API: https://langgraph-rag-hdkn.onrender.com
API reference: https://langgraph-rag-hdkn.onrender.com/docs
OpenAPI schema: https://langgraph-rag-hdkn.onrender.com/openapi.json
Health: https://langgraph-rag-hdkn.onrender.com/health
Readiness: https://langgraph-rag-hdkn.onrender.com/ready

The client workspace uses the website's same-origin API proxy. Workspace authentication, project-scoped Gateway exchange, and EvidenceFlow's per-client HttpOnly session cookie remain server-side. The API never exposes a reusable Gateway bearer to browser code.

## Live service check — 27 November 2026

The hosted service was checked directly during this change:

- /health returned HTTP 200.
- /ready returned HTTP 200.

This confirms that the HTTP service and its readiness dependencies responded at the time of the check. It does not, by itself, prove a complete upload, indexing, retrieval, citation-verification, or research workflow. Those still require a synthetic end-to-end test against the live workspace and configured external services.

## Required hosted configuration

The Render manifest declares the externally managed settings. The service depends on:

- OpenSearch endpoint and credentials.
- Jina reranking key when hosted reranking is enabled.
- Portfolio LLM Gateway URL and its identity-validation configuration.
- OpenRouter or other configured inference provider credentials.
- Tavily and optional primary-source credentials when those tools are enabled.
- The EvidenceFlow telemetry token when content-free evaluation events are enabled.

Render does not provision OpenSearch or third-party provider accounts. Do not copy user BYOK keys into the EvidenceFlow service environment; client provider credentials remain owned by the shared Portfolio Gateway.

## Document ingestion

The API validates upload size, file signatures and Office/ODF archive boundaries before parsing. Supported types are listed at the service root and in the OpenAPI/Studio API reference. Spreadsheet extraction includes XLS, XLSX, XLSM, XLSB and ODS; presentations include PPTX and ODP.

Use synthetic material for validation. Check that a spreadsheet's sheet names, headers and cell values are present in indexed evidence before testing a query that depends on a particular cell.

## Readiness checklist

1. Confirm /health, /ready, /docs and /openapi.json respond.
2. Launch EvidenceFlow API from an authenticated client workspace and verify that the session is established.
3. Upload a small synthetic PDF and workbook through POST /api/v1/documents.
4. Verify the uploaded records appear through GET /api/v1/documents.
5. Ask a question that requires a value in the workbook and inspect the cited evidence.
6. Test insufficient evidence and confirm the API abstains rather than inventing support.
7. Revoke the EvidenceFlow session and verify the per-client session is no longer active.

## Coordinated remediation verification — 22 December 2026

Latest verified code commit: `a341eceb376b1077cafc6195f649edec2d84b393`.

Latest implementation commit: `a341eceb376b1077cafc6195f649edec2d84b393` (sanitized cleanup-failure logging).
CI result for that commit: **223 passed**, 19 warnings; Python compile check passed. See [CI run 50878321068](https://github.com/AsaifAli/LangGraph-RAG/actions/runs/50878321068).

Latest inspected GitHub Actions run: [CI run 50877569318](https://github.com/AsaifAli/LangGraph-RAG/actions/runs/50877569318), successful.

- Python compile check: passed.
- Backend tests: **223 passed**, 19 warnings.

Code-level remediations included in this run:

- Citation `VERIFIED` now requires a non-empty positive normalized excerpt match against the exact registered evidence chunk and matching document identity. A valid evidence ID with an empty or fabricated short excerpt is no longer enough.
- An exact short excerpt can still be verified when it matches the source; short length alone is not accepted as proof.
- When OpenSearch bulk indexing returns partial errors, EvidenceFlow attempts an owner-, tenant- and document-scoped compensating delete before raising the ingestion failure. Cleanup failure does not mask the original error and logs only the document ID plus exception metadata.

These are source and CI results, not a live OpenSearch acceptance result.

## Integration remediation — 22 December 2026

Current main code commit: 8396f0f2ca7ed145add7273ca40a5d2373786c03.
CI: [run 50887656482](https://github.com/AsaifAli/LangGraph-RAG/actions/runs/50887656482) — **passed**.

Additional code-level controls added after the earlier 223-test remediation snapshot:

- The API persists an owner-scoped "ingesting" receipt with a stable document ID before indexing. Only "ready" documents are returned to the workspace or included in retrieval scope.
- Failed or interrupted uploads retain a hidden reconciliation receipt. The next owner request removes stale OpenSearch chunks with the same tenant/owner/document filter; an incomplete delete remains a retryable failure.
- Document deletion first persists a hidden receipt, then performs owner-scoped OpenSearch deletion. A failed metadata commit does not silently restore the document to retrieval.
- Each protected EvidenceFlow API request revalidates the encrypted child Gateway bearer against Gateway status, including active/expiry, project audience and the exact local owner scope. A locally valid cookie no longer overrides upstream revocation.
- Studio request correlation is propagated into run/evaluation telemetry; failed and timed-out turns emit bounded content-free failure events.

These are source and CI results. They do not prove live OpenSearch compensation, multi-replica workspace write serialization, or production browser acceptance. The current receipts close the process-crash visibility/cleanup gap in the single service instance, but cross-instance concurrent JSON-workspace writes still need a dedicated shared-store concurrency proof.

## Remaining production and external gates

1. Run synthetic PDF, workbook and image ingestion against the deployed OpenSearch service, then verify exact citations and insufficient-evidence abstention through the authenticated Studio route.
2. Test the compensating delete against a real partial bulk failure and confirm no orphan chunks remain. If OpenSearch is unavailable during cleanup, the error is logged; an operator reconciliation is still required.
3. Verify document removal, index refresh, re-upload and owner isolation across concurrent real workspace sessions.
4. Verify checkpoint persistence, retention, backup and restore against the hosted deployment; the 27 November health/readiness snapshot is historical only.
5. Verify the live Gateway/BFF cookie, handoff, session revocation and browser stream flow. The Studio Worker is external to this repository.
6. Do not describe the service as production-accepted from API health or CI alone.

## Local reproducibility

Start the API with Docker Compose:

    docker compose up --build

The API listens on port 8000 in the container and is mapped to port 18000 on the local host. Use the interactive reference at /docs.

## Coordinated portfolio remediation — current code and CI — 22 December 2026

Current main commit: `f553ccf4068460a78c7f891786264bd977e736b4`.
GitHub Actions: [CI run 50973564818](https://github.com/AsaifAli/LangGraph-RAG/actions/runs/50973564818) — **passed, 234 passed, 22 warnings**.

The current session integration also forwards the Studio v2 workspace assertion nonce through the EvidenceFlow API exchange to the Gateway. Gateway nonce consumption is atomic and rejects replay; EvidenceFlow’s consumer still independently validates the project session, owner scope, and revocation status on protected requests. The short/empty excerpt citation fix and owner-scoped ingest/delete receipt/reconciliation behavior remain covered by repository tests.

**Still partial/external:** deployed Studio Worker v2 rollout must be confirmed before Gateway v1 assertion compatibility is retired. Real OpenSearch partial-bulk-failure compensation, cross-instance concurrent workspace metadata writes, production owner-isolation under concurrent sessions, hosted checkpoint persistence/retention/backup/restore, and authenticated browser streaming are not established by this CI run. Run synthetic uploads/retrieval/citations/abstention/revoke against the deployed OpenSearch and Studio path before production acceptance.
