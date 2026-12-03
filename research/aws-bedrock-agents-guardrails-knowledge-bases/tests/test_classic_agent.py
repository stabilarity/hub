import json

from reliable_agent import classic_agent

SESSION = "classic-session-1"


def test_return_of_control_with_user_confirmation(stubs, cfg):
    ar = stubs.client("bedrock-agent-runtime")
    rc = {"returnControl": {"invocationId": "inv-1", "invocationInputs": [{"functionInvocationInput": {
        "actionGroup": "tickets", "function": "create_ticket", "actionInvocationType": "USER_CONFIRMATION",
        "parameters": [{"name": "summary", "type": "string", "value": "Backup failed"},
                       {"name": "severity", "type": "string", "value": "high"}]}}]}}
    stubs.add_stream("bedrock-agent-runtime", "invoke_agent", "completion", [rc],
                     extra={"contentType": "application/json", "sessionId": SESSION},
                     expected={"agentId": cfg.classic_agent_id, "agentAliasId": cfg.classic_agent_alias_id,
                               "sessionId": SESSION, "enableTrace": True, "inputText": "Open a ticket",
                               "sessionState": {"sessionAttributes": {"userId": "u-1", "tier": "standard"}}})
    stubs.add_stream("bedrock-agent-runtime", "invoke_agent", "completion",
                     [{"chunk": {"bytes": b"Ticket queued."}}],
                     extra={"contentType": "application/json", "sessionId": SESSION},
                     expected={"agentId": cfg.classic_agent_id, "agentAliasId": cfg.classic_agent_alias_id,
                               "sessionId": SESSION, "enableTrace": True, "sessionState": {
                                   "sessionAttributes": {"userId": "u-1", "tier": "standard"},
                                   "invocationId": "inv-1",
                                   "returnControlInvocationResults": [{"functionResult": {
                                       "actionGroup": "tickets", "function": "create_ticket",
                                       "confirmationState": "CONFIRM",
                                       "responseBody": {"TEXT": {"body": json.dumps({"queued": True})}}}}]}})
    seen = []
    out = classic_agent.invoke(ar, cfg, SESSION, "Open a ticket", "u-1", lambda req: seen.append(req) or True)
    assert out == "Ticket queued." and seen == [{"function": "create_ticket", "summary": "Backup failed",
                                                 "severity": "high"}]
