from shared.source_policy import classify_source_intent


def test_uploaded_record_with_external_benchmark_uses_both_sources():
    assert classify_source_intent(
        "Compare this uploaded agreement against current industry benchmarks."
    ) == "both"


def test_explicit_web_search_does_not_fall_back_to_an_unrelated_document():
    assert classify_source_intent(
        "Search the web for the latest public safety standards."
    ) == "web"


def test_explicit_document_summary_stays_document_grounded():
    assert classify_source_intent(
        "Summarize the uploaded agreement."
    ) == "documents"


def test_general_question_remains_with_model_router():
    assert classify_source_intent("Explain retrieval-augmented generation.") == "auto"


def test_internal_record_with_industry_benchmark_uses_both_sources():
    assert classify_source_intent(
        "Compare this uploaded agreement against the latest industry benchmark."
    ) == "both"


def test_internal_record_with_external_compliance_question_uses_both_sources():
    assert classify_source_intent(
        "Is this uploaded agreement compliant with current external requirements?"
    ) == "both"


def test_public_office_question_is_classified_by_semantic_router_not_keyword_special_case():
    # Source policy handles explicit source directives. Public-fact intent is
    # a semantic routing decision, not a hard-coded list of office titles.
    assert classify_source_intent("Who is the PM of Bangladesh?") == "auto"


def test_named_entity_question_is_not_assumed_to_name_a_document():
    # A company/entity can be mentioned inside any authorised document even
    # when its name is absent from the filename. The router should search the
    # authorised corpus rather than guess a document from a scenario keyword.
    assert classify_source_intent("Tell me about Gamma supplier") == "auto"
