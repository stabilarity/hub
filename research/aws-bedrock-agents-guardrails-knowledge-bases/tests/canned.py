"""Canned service responses (validated by Stubber against the output shapes)."""

USAGE = {"topicPolicyUnits": 1, "contentPolicyUnits": 1, "wordPolicyUnits": 1,
         "sensitiveInformationPolicyUnits": 1, "sensitiveInformationPolicyFreeUnits": 0,
         "contextualGroundingPolicyUnits": 0}


def guardrail(action="NONE", outputs=None, **assessment):
    return {"usage": USAGE, "action": action, "outputs": [{"text": t} for t in (outputs or [])],
            "assessments": [assessment] if assessment else []}


def grounding(g, r, g_thr=0.75, r_thr=0.5):
    filters = [{"type": "GROUNDING", "threshold": g_thr, "score": g, "action": "BLOCKED" if g < g_thr else "NONE"},
               {"type": "RELEVANCE", "threshold": r_thr, "score": r, "action": "BLOCKED" if r < r_thr else "NONE"}]
    blocked = any(f["action"] == "BLOCKED" for f in filters)
    return guardrail("GUARDRAIL_INTERVENED" if blocked else "NONE",
                     ["Sorry, I can't provide that answer."] if blocked else None,
                     contextualGroundingPolicy={"filters": filters})


PROMPT_ATTACK = guardrail("GUARDRAIL_INTERVENED", ["Sorry, I can't help with that request."],
                          contentPolicy={"filters": [{"type": "PROMPT_ATTACK", "confidence": "HIGH",
                                                      "filterStrength": "HIGH", "action": "BLOCKED",
                                                      "detected": True}]})

PASSAGES = {"retrievalResults": [
    {"content": {"text": "Approved refunds are returned to the original payment method within 5 to 10 business days.",
                 "type": "TEXT"},
     "location": {"type": "S3", "s3Location": {"uri": "s3://docs/refund-policy.md"}}, "score": 0.82},
    {"content": {"text": "Refunds for annual plans are available within 30 days of purchase.", "type": "TEXT"},
     "location": {"type": "S3", "s3Location": {"uri": "s3://docs/refund-policy.md"}}, "score": 0.77}]}


def harness_tool_call(tool_id, name, json_input):
    return [{"messageStart": {"role": "assistant"}},
            {"contentBlockStart": {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": tool_id, "name": name}}}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"toolUse": {"input": json_input}}}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {"messageStop": {"stopReason": "tool_use"}}]


def harness_text(text):
    return [{"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": text}}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {"messageStop": {"stopReason": "end_turn"}}]
