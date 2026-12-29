from shared.quality import evidence_conflict_candidates, numeric_support, should_abstain_from_kb


def test_abstains_when_kb_route_has_no_verified_evidence():
    assert should_abstain_from_kb(kb_requested=True, chunk_count=0, verified_count=0, web_used=False)


def test_does_not_abstain_from_web_only_turn():
    assert not should_abstain_from_kb(kb_requested=False, chunk_count=0, verified_count=0, web_used=True)


def test_detects_possible_numeric_evidence_conflict():
    answer = "The Cyber Liability sublimit is CAD 1,000,000."
    refs = [
        {"evidence_id": "E1", "content": "Cyber Liability sublimit is CAD 1,000,000 per claim."},
        {"evidence_id": "E2", "content": "Cyber Liability sublimit is CAD 2,000,000 per claim."},
    ]
    conflicts = evidence_conflict_candidates(answer, refs)
    assert conflicts
    assert set(conflicts[0]["evidence_ids"]) == {"E1", "E2"}


def test_does_not_flag_unrelated_numbers_in_same_document():
    answer = "The role requires 1-2+ years of experience."
    refs = [
        {"evidence_id": "E1", "content": "The role requires 1-2+ years of experience building automation systems."},
        {"evidence_id": "E2", "content": "The team will build four core automation agents."},
    ]
    assert evidence_conflict_candidates(answer, refs) == []


def test_does_not_flag_identical_duplicate_passages():
    answer = "The role requires 1-2+ years of experience."
    content = "The role requires 1-2+ years of experience building automation systems."
    refs = [
        {"evidence_id": "E1", "content": content},
        {"evidence_id": "E2", "content": content},
    ]
    assert evidence_conflict_candidates(answer, refs) == []



def test_numeric_claim_must_be_supported_by_its_own_cited_evidence():
    answer = "Gamma's total is USD 12,150 [EVID: E1]."
    evidence = [
        {"evidence_id": "E1", "content": "Gamma's total is USD 10,000."},
        {"evidence_id": "E2", "content": "Gamma's total is USD 12,150."},
    ]

    result = numeric_support(answer, evidence)

    assert result["numeric_claims_supported"] is False
    assert "12150" in result["unsupported_values"]


def test_numeric_claim_is_supported_by_its_cited_evidence():
    answer = "Gamma's total is USD 12,150 [EVID: E2]."
    evidence = [
        {"evidence_id": "E1", "content": "Gamma's total is USD 10,000."},
        {"evidence_id": "E2", "content": "Gamma's total is USD 12,150."},
    ]

    result = numeric_support(answer, evidence)

    assert result["numeric_claims_supported"] is True
    assert result["unsupported_values"] == []


def test_numeric_claim_without_a_citation_is_not_treated_as_grounded():
    result = numeric_support(
        "Gamma's total is USD 12,150.",
        [{"evidence_id": "E2", "content": "Gamma's total is USD 12,150."}],
    )

    assert result["numeric_claims_supported"] is False
    assert "12150" in result["unsupported_values"]


def test_web_numeric_claim_uses_its_web_source_not_unrelated_document_text():
    result = numeric_support(
        "The public fee is USD 125 [WEB: W1].",
        [
            {"evidence_id": "E1", "content": "The fee is USD 1250."},
            {"evidence_id": "W1", "content": "The public fee is USD 125."},
        ],
    )

    assert result["numeric_claims_supported"] is True
    assert result["unsupported_values"] == []
