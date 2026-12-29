from shared.source_policy import classify_source_intent


def test_external_benchmark_for_an_uploaded_quote_uses_both_sources():
    assert classify_source_intent(
        "Compare this uploaded supplier quotation against current market benchmarks."
    ) == "both"


def test_explicit_web_search_does_not_fall_back_to_an_unrelated_document():
    assert classify_source_intent(
        "Search the web for the latest public safety standards."
    ) == "web"


def test_explicit_document_summary_stays_document_grounded():
    assert classify_source_intent(
        "Summarize the uploaded supplier quotation."
    ) == "documents"


def test_general_question_remains_with_model_router():
    assert classify_source_intent("Explain retrieval-augmented generation.") == "auto"


def test_supplier_quote_market_fairness_question_uses_both_sources():
    assert classify_source_intent(
        "Compare this supplier quotation with the going market rate and tell me if it is fair."
    ) == "both"


def test_supplier_quote_fairness_question_uses_independent_external_evidence():
    assert classify_source_intent(
        "Is this supplier quote fair, overpriced, or a good deal?"
    ) == "both"


def test_public_office_question_uses_web_without_search_keyword():
    assert classify_source_intent("Who is the PM of Bangladesh?") == "web"


def test_full_public_office_title_uses_web_without_search_keyword():
    assert classify_source_intent("Who is the Prime Minister of Bangladesh?") == "web"



def test_public_office_question_is_classified_by_semantic_router_not_keyword_special_case():
    # Source policy handles explicit source directives. Public-fact intent is
    # a semantic routing decision, not a hard-coded list of office titles.
    assert classify_source_intent("Who is the PM of Bangladesh?") == "auto"


def test_named_entity_question_is_not_assumed_to_name_a_document():
    # A company/entity can be mentioned inside any authorised document even
    # when its name is absent from the filename. The router should search the
    # authorised corpus rather than guess a document from a scenario keyword.
    assert classify_source_intent("Tell me about Gamma supplier") == "auto"
