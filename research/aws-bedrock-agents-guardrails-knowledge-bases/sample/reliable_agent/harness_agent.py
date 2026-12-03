"""The agent loop on Amazon Bedrock AgentCore harness (the successor to Agents Classic).

Both tools are *inline functions*: the harness pauses and hands the call to this code.
That gives us three reliability hooks the model cannot skip:
  1. search_kb results pass through our Knowledge Base client, so we keep the passages
     and can run a contextual grounding check on the final answer;
  2. create_ticket is a side effect, so a human approves it first (return of control);
  3. allowedTools pins the tool set, so built-in shell/file tools are never offered.
"""
import json
from dataclasses import dataclass, field
from typing import Callable, List

from . import guard, kb

TOOLS = [
    {"type": "inline_function", "name": "search_kb", "config": {"inlineFunction": {
        "description": "Search the support knowledge base. Always call this before answering.",
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string"},
            "product": {"type": "string", "description": "optional product filter"}},
            "required": ["query"]}}}},
    {"type": "inline_function", "name": "create_ticket", "config": {"inlineFunction": {
        "description": "Open a support ticket. Requires human approval.",
        "inputSchema": {"type": "object", "properties": {
            "summary": {"type": "string"},
            "severity": {"type": "string", "enum": ["low", "medium", "high"]}},
            "required": ["summary", "severity"]}}}},
]
ALLOWED_TOOLS = ["@search_kb", "@create_ticket"]
REFUSAL = "I can't answer that reliably from our documentation. A support engineer will follow up."


@dataclass
class Turn:
    text: str = ""
    stop_reason: str = ""
    calls: List[dict] = field(default_factory=list)   # {id, name, input}


def read_stream(events) -> Turn:
    """Fold harness stream events into text + completed inline tool calls."""
    turn, open_calls = Turn(), {}
    for ev in events:
        if "contentBlockStart" in ev:
            start = ev["contentBlockStart"].get("start", {})
            if "toolUse" in start:
                open_calls[ev["contentBlockStart"]["contentBlockIndex"]] = {
                    "id": start["toolUse"]["toolUseId"], "name": start["toolUse"]["name"], "raw": ""}
        elif "contentBlockDelta" in ev:
            d = ev["contentBlockDelta"]
            delta = d.get("delta", {})
            if "text" in delta:
                turn.text += delta["text"]
            elif "toolUse" in delta and d["contentBlockIndex"] in open_calls:
                open_calls[d["contentBlockIndex"]]["raw"] += delta["toolUse"].get("input", "")
        elif "messageStop" in ev:
            turn.stop_reason = ev["messageStop"].get("stopReason", "")
        elif "runtimeClientError" in ev or "validationException" in ev:
            raise RuntimeError(f"harness error: {ev}")
    for c in open_calls.values():
        turn.calls.append({"id": c["id"], "name": c["name"], "input": json.loads(c["raw"] or "{}")})
    return turn


@dataclass
class Result:
    answer: str
    status: str                    # answered | blocked_input | refused_ungrounded | refused_no_sources
    sources: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    tickets: List[dict] = field(default_factory=list)


class SupportAgent:
    def __init__(self, cfg, runtime, agentcore, agent_runtime, approve: Callable[[dict], bool]):
        self.cfg, self.runtime, self.agentcore, self.agent_runtime = cfg, runtime, agentcore, agent_runtime
        self.approve = approve     # human-in-the-loop callback for side effects

    def _run_tool(self, call: dict, passages: list, tickets: list) -> dict:
        if call["name"] == "search_kb":
            found = kb.retrieve(self.agent_runtime, self.cfg, call["input"]["query"], call["input"].get("product"))
            passages.extend(found)
            body = [{"text": p.text, "source": p.uri} for p in found]
            return {"toolUseId": call["id"], "content": [{"json": {"passages": body}}], "status": "success"}
        if call["name"] == "create_ticket":
            if not self.approve(call["input"]):
                return {"toolUseId": call["id"], "content": [{"text": "User declined."}], "status": "error"}
            tickets.append(call["input"])   # replace with your ticketing API call
            return {"toolUseId": call["id"], "content": [{"text": "Ticket queued."}], "status": "success"}
        return {"toolUseId": call["id"], "content": [{"text": "Unknown tool."}], "status": "error"}

    def ask(self, question: str, session_id: str) -> Result:
        gate = guard.check_input(self.runtime, self.cfg, question)
        if not gate.allowed:
            return Result(gate.text, "blocked_input", reasons=gate.reasons)

        passages, tickets = [], []
        messages = [{"role": "user", "content": [{"text": gate.text}]}]
        turn = Turn()
        for _ in range(self.cfg.max_turns):
            resp = self.agentcore.invoke_harness(
                harnessArn=self.cfg.harness_arn, runtimeSessionId=session_id,
                messages=messages, tools=TOOLS, allowedTools=ALLOWED_TOOLS,
                maxIterations=self.cfg.max_iterations)
            turn = read_stream(resp["stream"])
            if turn.stop_reason != "tool_use":
                break
            results = [self._run_tool(c, passages, tickets) for c in turn.calls]
            messages = [{"role": "user", "content": [{"toolResult": r} for r in results]}]

        if not passages:
            return Result(REFUSAL, "refused_no_sources", tickets=tickets)
        check = guard.check_output(self.runtime, self.cfg, turn.text, [p.text for p in passages], question)
        if not check.allowed:
            return Result(REFUSAL, "refused_ungrounded", reasons=check.reasons, tickets=tickets)
        return Result(check.text, "answered", sorted({p.uri for p in passages}), check.reasons, tickets)
