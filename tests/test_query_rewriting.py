import asyncio
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage

from agents.custom_langgraph_poc import (
    _needs_contextual_rewrite,
    _needs_document_context_resolution,
    _normalize_document_scope_resolution,
    _resolve_group_document_ids,
    _effective_document_mode,
    _is_document_inventory_query,
    _format_document_inventory_answer,
    _rewrite_followup_query,
    _rewrite_query_context,
)


class StubRewriteModel:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self.response)


def test_standalone_question_does_not_need_contextual_rewriting():
    history = [
        HumanMessage(content="What does the agreement say about renewal?"),
        AIMessage(content="It renews annually unless notice is given."),
    ]

    assert not _needs_contextual_rewrite("What is the governing law?", history)


def test_pronoun_and_follow_up_questions_are_recognized_as_contextual():
    history = [HumanMessage(content="Summarize the employment agreement.")]

    assert _needs_contextual_rewrite("What about its termination notice?", history)
    assert _needs_contextual_rewrite("And the exceptions?", history)
    assert _needs_contextual_rewrite("What does the second one say?", history)


def test_follow_up_is_rewritten_as_a_standalone_question_using_chat_context():
    history = [
        HumanMessage(content="What are the termination and renewal provisions in the contract?"),
        AIMessage(content="The contract renews annually and requires 60 days' notice for termination."),
    ]
    model = StubRewriteModel(
        '{"rewritten_query":"What renewal notice period and termination notice period does the contract require?"}'
    )

    rewritten = asyncio.run(
        _rewrite_followup_query(model, "What about its notice period?", history)
    )

    assert rewritten == "What renewal notice period and termination notice period does the contract require?"
    assert len(model.calls) == 1
    assert "termination and renewal provisions" in model.calls[0][1].content
    assert "What about its notice period?" in model.calls[0][1].content


def test_malformed_rewrite_response_falls_back_to_the_original_question():
    history = [HumanMessage(content="Explain the supplier agreement.")]
    model = StubRewriteModel("The supplier requires 30 days of notice.")

    rewritten = asyncio.run(_rewrite_followup_query(model, "What about its term?", history))

    assert rewritten == "What about its term?"


def test_rewriter_is_not_called_for_standalone_questions_or_without_history():
    history = [HumanMessage(content="Tell me about the supplier agreement.")]
    model = StubRewriteModel('{"rewritten_query":"incorrect rewrite"}')

    standalone = asyncio.run(_rewrite_followup_query(model, "What is the payment schedule?", history))
    first_turn = asyncio.run(_rewrite_followup_query(model, "What about it?", []))

    assert standalone == "What is the payment schedule?"
    assert first_turn == "What about it?"
    assert model.calls == []



def test_why_only_follow_up_is_contextual_but_standalone_why_question_is_not():
    history = [HumanMessage(content="The policy excludes water damage.")]

    assert _needs_contextual_rewrite("Why?", history)
    assert not _needs_contextual_rewrite("Why does the contract have a renewal clause?", history)



def test_catalogue_aware_rewriter_resolves_an_alias_to_an_authorised_document_id():
    catalogue = [
        {"document_id": "doc-contract-a", "name": "Acme_Master_Service_Agreement.pdf", "position": 1},
        {"document_id": "doc-policy-b", "name": "Northwind_Security_Policy.docx", "position": 2},
    ]
    model = StubRewriteModel(
        '{"rewritten_query":"Summarize the Acme master service agreement.","document_scope":"selected","selected_document_ids":["doc-contract-a"]}'
    )

    result = asyncio.run(_rewrite_query_context(
        model,
        "tell me about Acme",
        [],
        catalogue,
    ))

    assert result["rewritten_query"] == "Summarize the Acme master service agreement."
    assert result["document_scope_resolution"] == "selected"
    assert result["selected_document_ids"] == ["doc-contract-a"]
    assert "authorised_document_catalogue" in model.calls[0][1].content
    assert "doc-contract-a" in model.calls[0][1].content


def test_catalogue_aware_rewriter_uses_model_selected_ids_for_a_multi_document_comparison():
    catalogue = [
        {"document_id": "doc-a", "name": "Acme_Contract.pdf", "position": 1},
        {"document_id": "doc-b", "name": "Northwind_Contract.pdf", "position": 2},
        {"document_id": "doc-c", "name": "Annual_Budget.xlsx", "position": 3},
    ]
    model = StubRewriteModel(
        '{"rewritten_query":"Compare the Acme contract and Northwind contract overall.","document_scope":"selected","selected_document_ids":["doc-a","doc-b"]}'
    )

    result = asyncio.run(_rewrite_query_context(model, "compare both", [], catalogue))

    assert result["document_scope_resolution"] == "selected"
    assert result["selected_document_ids"] == ["doc-a", "doc-b"]
    assert "Annual_Budget.xlsx" in model.calls[0][1].content


def test_collection_summary_resolves_to_every_authorised_document():
    catalogue = [
        {"document_id": "doc-a", "name": "Acme_Contract.pdf", "position": 1},
        {"document_id": "doc-b", "name": "Northwind_Policy.pdf", "position": 2},
    ]
    model = StubRewriteModel(
        '{"rewritten_query":"Summarize all uploaded documents separately.","document_scope":"all","selected_document_ids":[]}'
    )

    result = asyncio.run(_rewrite_query_context(model, "summarize the documents", [], catalogue))

    assert result["document_scope_resolution"] == "all"
    assert result["selected_document_ids"] == ["doc-a", "doc-b"]


def test_unresolved_reference_fails_closed_instead_of_selecting_an_arbitrary_document():
    catalogue = [
        {"document_id": "doc-a", "name": "Acme_Contract.pdf", "position": 1},
        {"document_id": "doc-b", "name": "Northwind_Policy.pdf", "position": 2},
    ]
    model = StubRewriteModel(
        '{"rewritten_query":"Summarize the Acme annex.","document_scope":"ambiguous","selected_document_ids":[]}'
    )

    result = asyncio.run(_rewrite_query_context(model, "summarize the second annex", [], catalogue))

    assert result["document_scope_resolution"] == "ambiguous"
    assert result["selected_document_ids"] == []


def test_query_resolver_rejects_ids_outside_the_authorised_catalogue():
    catalogue = [{"document_id": "doc-a", "name": "Acme_Contract.pdf", "position": 1}]
    model = StubRewriteModel(
        '{"rewritten_query":"Summarize another file.","document_scope":"selected","selected_document_ids":["foreign-doc"]}'
    )

    result = asyncio.run(_rewrite_query_context(model, "summarize the attached file", [], catalogue))

    assert result["document_scope_resolution"] == "ambiguous"
    assert result["selected_document_ids"] == []


def test_public_question_does_not_trigger_document_catalogue_resolution():
    catalogue = [{"document_id": "doc-a", "name": "Acme_Contract.pdf", "position": 1}]
    model = StubRewriteModel(
        '{"rewritten_query":"incorrect","document_scope":"selected","selected_document_ids":["doc-a"]}'
    )

    result = asyncio.run(_rewrite_query_context(
        model,
        "Who is the prime minister of Nepal?",
        [],
        catalogue,
    ))

    assert result["rewritten_query"] == "Who is the prime minister of Nepal?"
    assert result["document_scope_resolution"] == "not_applicable"
    assert model.calls == []



def test_document_reference_is_not_discarded_as_not_applicable():
    catalogue = [
        {"document_id": "doc-a", "name": "Acme_Contract.pdf", "position": 1},
        {"document_id": "doc-b", "name": "Northwind_Policy.pdf", "position": 2},
    ]
    model = StubRewriteModel(
        '{"rewritten_query":"Summarize the attached file.","document_scope":"not_applicable","selected_document_ids":[]}'
    )

    result = asyncio.run(_rewrite_query_context(model, "summarize the attached file", [], catalogue))

    assert result["document_scope_resolution"] == "ambiguous"
    assert result["selected_document_ids"] == []


def test_unparseable_document_rewrite_fails_closed():
    catalogue = [
        {"document_id": "doc-a", "name": "Acme_Contract.pdf", "position": 1},
        {"document_id": "doc-b", "name": "Northwind_Policy.pdf", "position": 2},
    ]
    model = StubRewriteModel("I will use the Acme contract.")

    result = asyncio.run(_rewrite_query_context(model, "tell me about Acme", [], catalogue))

    assert result["document_scope_resolution"] == "ambiguous"
    assert result["selected_document_ids"] == []
    assert result["rewritten_query"] == "tell me about Acme"



def test_web_follow_up_is_not_mistaken_for_an_unresolved_document_reference():
    catalogue = [
        {"document_id": "doc-a", "name": "Acme_Contract.pdf", "position": 1},
    ]
    history = [
        HumanMessage(content="Who is the prime minister of Nepal?"),
        AIMessage(content="The current prime minister is [WEB: W1]."),
    ]
    model = StubRewriteModel(
        '{"rewritten_query":"Why is the Nepalese government structured this way?","document_scope":"not_applicable","selected_document_ids":[]}'
    )

    result = asyncio.run(_rewrite_query_context(model, "Why?", history, catalogue))

    assert result["document_scope_resolution"] == "not_applicable"
    assert result["rewritten_query"] == "Why is the Nepalese government structured this way?"


def test_document_follow_up_cannot_drop_its_existing_evidence_context():
    catalogue = [
        {"document_id": "doc-a", "name": "Acme_Contract.pdf", "position": 1},
    ]
    history = [
        HumanMessage(content="Summarize the Acme contract."),
        AIMessage(content="The contract has a 60-day notice period [EVID: E1]."),
    ]
    model = StubRewriteModel(
        '{"rewritten_query":"What is the Acme contract renewal provision?","document_scope":"not_applicable","selected_document_ids":[]}'
    )

    result = asyncio.run(_rewrite_query_context(
        model,
        "What about its renewal?",
        history,
        catalogue,
    ))

    assert result["document_scope_resolution"] == "ambiguous"
    assert result["selected_document_ids"] == []



def test_standalone_greeting_skips_catalogue_resolution():
    catalogue = [
        {"document_id": "doc-a", "name": "Acme_Contract.pdf", "position": 1},
    ]
    assert not _needs_document_context_resolution("Hello!", [], catalogue)


def test_standalone_public_office_question_skips_catalogue_resolution():
    catalogue = [
        {"document_id": "doc-a", "name": "Acme_Contract.pdf", "position": 1},
    ]
    assert not _needs_document_context_resolution(
        "Who is the prime minister of Nepal?", [], catalogue
    )


def test_relative_group_reference_triggers_resolution_without_a_filename():
    catalogue = [
        {"document_id": "doc-a", "name": "Acme_Contract.pdf", "position": 1},
        {"document_id": "doc-b", "name": "Northwind_Policy.pdf", "position": 2},
    ]
    assert _needs_document_context_resolution("Compare both", [], catalogue)
    assert _needs_document_context_resolution("Summarize the second one", [], catalogue)


def test_catalogue_alias_triggers_resolution_without_literal_filename():
    catalogue = [
        {"document_id": "doc-a", "name": "Acme_Contract.pdf", "position": 1},
        {"document_id": "doc-b", "name": "Northwind_Policy.pdf", "position": 2},
    ]
    assert _needs_document_context_resolution("Tell me about Northwind", [], catalogue)



def test_compare_both_plural_group_selects_exactly_two_matching_catalogue_entries():
    catalogue = [
        {"document_id": "alpha", "name": "01_module_alpha.txt", "position": 1},
        {"document_id": "network", "name": "02_network_upgrade_spec.txt", "position": 2},
        {"document_id": "gamma", "name": "03_module_gamma.txt", "position": 3},
    ]

    assert _resolve_group_document_ids("Compare both the modules", catalogue) == [
        "alpha",
        "gamma",
    ]


def test_group_resolution_does_not_guess_when_more_than_two_files_match():
    catalogue = [
        {"document_id": "alpha", "name": "alpha_module.txt", "position": 1},
        {"document_id": "gamma", "name": "gamma_module.txt", "position": 2},
        {"document_id": "delta", "name": "delta_module.txt", "position": 3},
    ]

    assert _resolve_group_document_ids("Compare both modules", catalogue) == []


def test_unresolved_model_scope_is_recovered_only_from_a_unique_catalogue_group():
    catalogue = [
        {"document_id": "alpha", "name": "01_module_alpha.txt", "position": 1},
        {"document_id": "network", "name": "02_network_upgrade_spec.txt", "position": 2},
        {"document_id": "gamma", "name": "03_module_gamma.txt", "position": 3},
    ]

    result = _normalize_document_scope_resolution(
        {"document_scope": "not_applicable", "selected_document_ids": []},
        catalogue,
        "Compare both the modules",
    )

    assert result == {
        "document_scope_resolution": "selected",
        "selected_document_ids": ["alpha", "gamma"],
    }


def test_plural_catalogue_alias_triggers_document_context_resolution():
    catalogue = [
        {"document_id": "alpha", "name": "01_module_alpha.txt", "position": 1},
        {"document_id": "gamma", "name": "03_module_gamma.txt", "position": 2},
    ]

    assert _needs_document_context_resolution("Compare modules", [], catalogue)


def test_explicit_compare_intent_overrides_a_search_tool_default():
    assert _effective_document_mode("Compare both the modules", "SEARCH") == "COMPARE"
    assert _effective_document_mode("Compare the two proposals", "search") == "COMPARE"


def test_model_selected_mode_is_preserved_when_query_has_no_explicit_summary_or_compare_intent():
    assert _effective_document_mode("What are the key terms?", "SUMMARY") == "SUMMARY"


def test_document_inventory_question_uses_catalogue_without_calling_resolver():
    catalogue = [
        {"document_id": "doc-a", "name": "annual_report.pdf", "position": 1},
        {"document_id": "doc-b", "name": "implementation_plan.xlsx", "position": 2},
    ]
    model = StubRewriteModel(
        '{"rewritten_query":"incorrect","document_scope":"ambiguous","selected_document_ids":[]}'
    )

    result = asyncio.run(
        _rewrite_query_context(
            model,
            "Which documents do you have in your context?",
            [],
            catalogue,
        )
    )

    assert result["document_inventory_requested"] is True
    assert result["document_scope_resolution"] == "not_applicable"
    assert result["selected_document_ids"] == []
    assert model.calls == []


def test_document_inventory_query_is_not_confused_with_a_content_question():
    assert _is_document_inventory_query("List the files in my workspace.")
    assert _is_document_inventory_query("What documents are available?")
    assert _is_document_inventory_query("How many attachments do you have?")
    assert not _is_document_inventory_query(
        "Which document contains the payment schedule?"
    )


def test_document_inventory_answer_uses_only_the_authorised_catalogue():
    answer = _format_document_inventory_answer(
        ["doc-a", "doc-b", "doc-c"],
        {
            "doc-a": "annual_report.pdf",
            "doc-b": "implementation_plan.xlsx",
            "doc-c": "security_policy.docx",
        },
    )

    assert "3 documents" in answer
    assert "annual_report.pdf" in answer
    assert "implementation_plan.xlsx" in answer
    assert "security_policy.docx" in answer
    assert "doc-a" not in answer


def test_document_inventory_answer_handles_an_empty_catalogue():
    answer = _format_document_inventory_answer([], {})

    assert "no documents" in answer.lower()


def test_generic_collection_comparison_selects_the_current_document_collection():
    catalogue = [
        {"document_id": "doc-a", "name": "annual_report.pdf", "position": 1},
        {"document_id": "doc-b", "name": "implementation_plan.xlsx", "position": 2},
        {"document_id": "doc-c", "name": "security_policy.docx", "position": 3},
    ]

    result = _normalize_document_scope_resolution(
        {"document_scope": "ambiguous", "selected_document_ids": []},
        catalogue,
        "Compare the documents and identify the strongest option.",
    )

    assert result == {
        "document_scope_resolution": "all",
        "selected_document_ids": ["doc-a", "doc-b", "doc-c"],
    }


def test_both_documents_only_resolves_to_collection_when_exactly_two_exist():
    catalogue = [
        {"document_id": "doc-a", "name": "annual_report.pdf", "position": 1},
        {"document_id": "doc-b", "name": "implementation_plan.xlsx", "position": 2},
        {"document_id": "doc-c", "name": "security_policy.docx", "position": 3},
    ]

    result = _normalize_document_scope_resolution(
        {"document_scope": "not_applicable", "selected_document_ids": []},
        catalogue,
        "Compare both documents.",
    )

    assert result == {
        "document_scope_resolution": "ambiguous",
        "selected_document_ids": [],
    }


def test_both_documents_resolves_to_collection_when_exactly_two_exist():
    catalogue = [
        {"document_id": "doc-a", "name": "annual_report.pdf", "position": 1},
        {"document_id": "doc-b", "name": "implementation_plan.xlsx", "position": 2},
    ]

    result = _normalize_document_scope_resolution(
        {"document_scope": "not_applicable", "selected_document_ids": []},
        catalogue,
        "Compare both documents.",
    )

    assert result == {
        "document_scope_resolution": "all",
        "selected_document_ids": ["doc-a", "doc-b"],
    }


def test_generic_collection_comparison_resolves_without_model_router():
    catalogue = [
        {"document_id": "doc-a", "name": "annual_report.pdf", "position": 1},
        {"document_id": "doc-b", "name": "implementation_plan.xlsx", "position": 2},
    ]
    model = StubRewriteModel(
        '{"rewritten_query":"incorrect","document_scope":"ambiguous","selected_document_ids":[]}'
    )

    result = asyncio.run(
        _rewrite_query_context(
            model,
            "Compare the documents and give the strongest overall option.",
            [],
            catalogue,
        )
    )

    assert result["document_scope_resolution"] == "all"
    assert result["selected_document_ids"] == ["doc-a", "doc-b"]
    assert result["document_inventory_requested"] is False
    assert model.calls == []

