"""Negative controls: the verification harness itself must reject invalid calls."""
import pytest
from botocore.exceptions import ParamValidationError

import canned


def _armed(stubs):
    rt = stubs.client("bedrock-runtime")
    stubs.stubbers["bedrock-runtime"].add_response("apply_guardrail", canned.guardrail())
    return rt


def _disarm(stubs):
    stubs.stubbers["bedrock-runtime"]._queue.clear()   # the rejected call never consumed it


def test_unknown_parameter_is_rejected(stubs, cfg):
    rt = _armed(stubs)
    with pytest.raises(ParamValidationError):
        rt.apply_guardrail(guardrailIdentifier="g", guardrailVersion="1", source="INPUT",
                           content=[{"text": {"text": "x"}}], notAParameter=1)
    _disarm(stubs)


def test_missing_required_parameter_is_rejected(stubs, cfg):
    rt = _armed(stubs)
    with pytest.raises(ParamValidationError):
        rt.apply_guardrail(guardrailIdentifier="g", guardrailVersion="1", content=[{"text": {"text": "x"}}])
    _disarm(stubs)


def test_bad_enum_is_rejected(stubs, cfg):
    rt = _armed(stubs)
    with pytest.raises(AssertionError, match="enum"):
        rt.apply_guardrail(guardrailIdentifier="g", guardrailVersion="1", source="INPUT",
                           content=[{"text": {"text": "x", "qualifiers": ["grounding_sourcex"]}}])
    _disarm(stubs)


def test_bad_stream_event_is_rejected(stubs, cfg):
    with pytest.raises(AssertionError, match="enum"):
        stubs.add_stream("bedrock-agentcore", "invoke_harness", "stream",
                         [{"messageStop": {"stopReason": "tool_usex"}}])
