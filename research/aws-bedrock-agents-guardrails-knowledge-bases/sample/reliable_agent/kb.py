"""Knowledge Base access: Retrieve (passages + source URIs) and
RetrieveAndGenerate (answer + citations, with the guardrail attached)."""
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Passage:
    text: str
    uri: str
    score: float


def retrieve(agent_runtime, cfg, query: str, product: Optional[str] = None) -> List[Passage]:
    vector_cfg = {"numberOfResults": cfg.top_k}
    if product:  # metadata filtering narrows retrieval to one product's documents
        vector_cfg["filter"] = {"equals": {"key": "product", "value": product}}
    resp = agent_runtime.retrieve(
        knowledgeBaseId=cfg.knowledge_base_id,
        retrievalQuery={"text": query},
        retrievalConfiguration={"vectorSearchConfiguration": vector_cfg},
    )
    out = []
    for r in resp["retrievalResults"]:
        uri = r.get("location", {}).get("s3Location", {}).get("uri", "unknown")
        out.append(Passage(r["content"].get("text", ""), uri, r.get("score", 0.0)))
    return out


@dataclass
class CitedAnswer:
    text: str
    sources: List[str]
    guardrail_action: str


def answer_with_citations(agent_runtime, cfg, query: str) -> CitedAnswer:
    resp = agent_runtime.retrieve_and_generate(
        input={"text": query},
        retrieveAndGenerateConfiguration={
            "type": "KNOWLEDGE_BASE",
            "knowledgeBaseConfiguration": {
                "knowledgeBaseId": cfg.knowledge_base_id,
                "modelArn": cfg.generation_model_arn,
                "retrievalConfiguration": {"vectorSearchConfiguration": {"numberOfResults": cfg.top_k}},
                "generationConfiguration": {
                    "guardrailConfiguration": {
                        "guardrailId": cfg.guardrail_id,
                        "guardrailVersion": cfg.guardrail_version,
                    }
                },
            },
        },
    )
    sources = sorted({
        ref.get("location", {}).get("s3Location", {}).get("uri", "unknown")
        for c in resp.get("citations", [])
        for ref in c.get("retrievedReferences", [])
    })
    action = resp.get("guardrailAction", "NONE")
    if action == "INTERVENED":
        return CitedAnswer(resp["output"]["text"], [], action)
    if not sources:  # no citation, no answer
        return CitedAnswer("I could not find this in the knowledge base.", [], "NO_CITATIONS")
    return CitedAnswer(resp["output"]["text"], sources, action)
