"""Guardrails as an independent check (ApplyGuardrail), decoupled from the model.

check_input  -> content filters, prompt attack, denied topics, words, PII on the user turn.
check_output -> the same policies on the answer, plus contextual grounding: the answer is
                scored against the retrieved passages (grounding) and the question (relevance).
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Verdict:
    allowed: bool
    text: str                      # original text, masked text, or the blocked message
    reasons: List[str] = field(default_factory=list)
    grounding: Optional[float] = None
    relevance: Optional[float] = None


def _parse(resp: dict, original: str) -> Verdict:
    reasons, scores = [], {}
    for a in resp.get("assessments", []):
        for t in a.get("topicPolicy", {}).get("topics", []):
            if t["action"] == "BLOCKED":
                reasons.append(f"denied_topic:{t['name']}")
        for f in a.get("contentPolicy", {}).get("filters", []):
            if f["action"] == "BLOCKED":
                reasons.append(f"content:{f['type']}")
        for w in a.get("wordPolicy", {}).get("customWords", []) + a.get("wordPolicy", {}).get("managedWordLists", []):
            if w["action"] == "BLOCKED":
                reasons.append("word")
        for p in a.get("sensitiveInformationPolicy", {}).get("piiEntities", []):
            if p["action"] != "NONE":
                reasons.append(f"pii:{p['type']}:{p['action']}")
        for g in a.get("contextualGroundingPolicy", {}).get("filters", []):
            scores[g["type"]] = g["score"]
            if g["action"] == "BLOCKED":
                reasons.append(f"{g['type'].lower()}<{g['threshold']}")
    intervened = resp["action"] == "GUARDRAIL_INTERVENED"
    text = resp["outputs"][0]["text"] if intervened and resp.get("outputs") else original
    # Masking (ANONYMIZED) intervenes but the text may still be served.
    hard_block = intervened and any(not r.endswith(":ANONYMIZED") for r in reasons)
    return Verdict(not hard_block, text, reasons, scores.get("GROUNDING"), scores.get("RELEVANCE"))


def check_input(runtime, cfg, user_text: str) -> Verdict:
    resp = runtime.apply_guardrail(
        guardrailIdentifier=cfg.guardrail_id,
        guardrailVersion=cfg.guardrail_version,
        source="INPUT",
        content=[{"text": {"text": user_text}}],
    )
    return _parse(resp, user_text)


def check_output(runtime, cfg, answer: str, passages: List[str], question: str) -> Verdict:
    content = [{"text": {"text": p, "qualifiers": ["grounding_source"]}} for p in passages]
    content.append({"text": {"text": question, "qualifiers": ["query"]}})
    content.append({"text": {"text": answer, "qualifiers": ["guard_content"]}})
    resp = runtime.apply_guardrail(
        guardrailIdentifier=cfg.guardrail_id,
        guardrailVersion=cfg.guardrail_version,
        source="OUTPUT",
        content=content,
    )
    v = _parse(resp, answer)
    # Belt and braces: enforce the app's own floor even if the guardrail draft changes.
    if v.grounding is not None and v.grounding < cfg.grounding_threshold:
        v.allowed, v.reasons = False, v.reasons + ["app_grounding_floor"]
    if v.relevance is not None and v.relevance < cfg.relevance_threshold:
        v.allowed, v.reasons = False, v.reasons + ["app_relevance_floor"]
    return v
