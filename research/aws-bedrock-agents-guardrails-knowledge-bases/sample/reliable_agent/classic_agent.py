"""InvokeAgent for accounts that already run Amazon Bedrock Agents Classic
(closed to new customers since July 30, 2026; see the README).

Shows sessionAttributes (trusted context the user cannot edit), trace, and
return of control with user confirmation for a function-schema action group."""
import json
from typing import Callable


def invoke(agent_runtime, cfg, session_id: str, text: str, user_id: str,
           approve: Callable[[dict], bool], max_rounds: int = 3) -> str:
    state = {"sessionAttributes": {"userId": user_id, "tier": "standard"}}
    kwargs = {"inputText": text}
    answer = ""
    for _ in range(max_rounds):
        resp = agent_runtime.invoke_agent(
            agentId=cfg.classic_agent_id, agentAliasId=cfg.classic_agent_alias_id,
            sessionId=session_id, enableTrace=True, sessionState=state, **kwargs)
        pending = None
        for ev in resp["completion"]:
            if "chunk" in ev:
                answer += ev["chunk"]["bytes"].decode("utf-8")
            elif "returnControl" in ev:
                pending = ev["returnControl"]
        if pending is None:
            return answer
        results = []
        for inv in pending["invocationInputs"]:
            fn = inv["functionInvocationInput"]
            params = {p["name"]: p["value"] for p in fn.get("parameters", [])}
            ok = approve({"function": fn["function"], **params})
            results.append({"functionResult": {
                "actionGroup": fn["actionGroup"], "function": fn["function"],
                "confirmationState": "CONFIRM" if ok else "DENY",
                "responseBody": {"TEXT": {"body": json.dumps({"queued": ok})}}}})
        state = {"sessionAttributes": state["sessionAttributes"],
                 "invocationId": pending["invocationId"],
                 "returnControlInvocationResults": results}
        kwargs = {}  # inputText is ignored when results are returned
    return answer
