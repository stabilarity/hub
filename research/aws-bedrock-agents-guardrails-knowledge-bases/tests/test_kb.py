from reliable_agent import kb
import canned


def test_retrieve_with_metadata_filter(stubs, cfg):
    ar = stubs.client("bedrock-agent-runtime")
    stubs.add("bedrock-agent-runtime", "retrieve", canned.PASSAGES, {
        "knowledgeBaseId": cfg.knowledge_base_id, "retrievalQuery": {"text": "refund time"},
        "retrievalConfiguration": {"vectorSearchConfiguration": {
            "numberOfResults": 5, "filter": {"equals": {"key": "product", "value": "backup"}}}}})
    ps = kb.retrieve(ar, cfg, "refund time", product="backup")
    assert len(ps) == 2 and ps[0].uri == "s3://docs/refund-policy.md"


def _rag(text, citations, action="NONE"):
    return {"output": {"text": text}, "sessionId": "s-1", "guardrailAction": action, "citations": citations}


CITATION = [{"generatedResponsePart": {"textResponsePart": {"text": "5 to 10 business days", "span": {"start": 0, "end": 21}}},
             "retrievedReferences": [{"content": {"text": "within 5 to 10 business days", "type": "TEXT"},
                                      "location": {"type": "S3", "s3Location": {"uri": "s3://docs/refund-policy.md"}}}]}]


def test_rag_with_citations_answers(stubs, cfg):
    ar = stubs.client("bedrock-agent-runtime")
    stubs.add("bedrock-agent-runtime", "retrieve_and_generate", _rag("Refunds take 5 to 10 business days.", CITATION))
    a = kb.answer_with_citations(ar, cfg, "How long do refunds take?")
    assert a.sources == ["s3://docs/refund-policy.md"] and a.guardrail_action == "NONE"


def test_rag_without_citations_refuses(stubs, cfg):
    ar = stubs.client("bedrock-agent-runtime")
    stubs.add("bedrock-agent-runtime", "retrieve_and_generate", _rag("Probably a week.", []))
    a = kb.answer_with_citations(ar, cfg, "How long do refunds take?")
    assert a.sources == [] and a.guardrail_action == "NO_CITATIONS"


def test_rag_guardrail_intervened(stubs, cfg):
    ar = stubs.client("bedrock-agent-runtime")
    stubs.add("bedrock-agent-runtime", "retrieve_and_generate",
              _rag("Sorry, I can't provide that answer.", [], "INTERVENED"))
    a = kb.answer_with_citations(ar, cfg, "Can I sue you?")
    assert a.guardrail_action == "INTERVENED" and a.sources == []
