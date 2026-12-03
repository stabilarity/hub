"""Offline verification harness.

Every AWS call goes through a real boto3 client whose requests are validated by
botocore against the service model (parameter validation) and intercepted by
botocore.stub.Stubber.  Canned responses are validated against the output shape.
Event-stream responses (InvokeHarness, InvokeAgent) cannot be expressed as Stubber
dicts, so each canned event is validated against the event-stream member shape
and injected after the stubbed call returns.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import boto3
import botocore
import pytest
from botocore.stub import Stubber
from botocore.validate import ParamValidator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sample"))
os.environ.setdefault("AWS_ACCESS_KEY_ID", "testing")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "testing")

from reliable_agent.config import Config  # noqa: E402

VALIDATED_OPS = {}          # "service:Operation" -> number of stubbed calls
EVENTS_VALIDATED = {"count": 0}
ENUM_CHECKS = {"values_checked": 0}


def enum_errors(value, shape, path="$"):
    """botocore's ParamValidator checks types, required members, unknown keys and
    min lengths but not enum membership, so the harness checks enums strictly."""
    errs = []
    if shape is None or value is None:
        return errs
    if getattr(shape, "enum", None) and isinstance(value, str):
        ENUM_CHECKS["values_checked"] += 1
        if value not in shape.enum:
            errs.append(f"{path}: {value!r} not in {shape.enum}")
    if shape.type_name == "structure" and isinstance(value, dict):
        for k, v in value.items():
            if k in shape.members:
                errs += enum_errors(v, shape.members[k], f"{path}.{k}")
    elif shape.type_name == "list" and isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            errs += enum_errors(v, shape.member, f"{path}[{i}]")
    elif shape.type_name == "map" and isinstance(value, dict):
        for k, v in value.items():
            errs += enum_errors(v, shape.value, f"{path}[{k}]")
    return errs


def _check_request_enums(params=None, model=None, **_):
    errs = enum_errors(params, model.input_shape)
    if errs:
        raise AssertionError("request enum violation: " + "; ".join(errs))
REGION = "us-east-1"


@pytest.fixture
def cfg():
    return Config(region=REGION, guardrail_id="gr-abc123def456", guardrail_version="1",
                  knowledge_base_id="KB12345678",
                  harness_arn="arn:aws:bedrock-agentcore:us-east-1:123456789012:harness/reliable_support_agent-AbC1234567",
                  generation_model_arn="arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.amazon.nova-2-lite-v1:0",
                  classic_agent_id="AGENT12345", classic_agent_alias_id="ALIAS12345")


class Stubs:
    """One Stubber per client plus an event queue for event-stream operations."""

    def __init__(self):
        self.clients, self.stubbers, self.event_queue = {}, {}, {}

    def client(self, service):
        if service not in self.clients:
            c = boto3.client(service, region_name=REGION)
            self.clients[service], self.stubbers[service] = c, Stubber(c)
            c.meta.events.register("after-call", self._inject_events)
            c.meta.events.register("before-parameter-build", _check_request_enums)
            self.stubbers[service].activate()
        return self.clients[service]

    def add(self, service, op_snake, response, expected=None):
        c = self.client(service)
        op = c.meta.method_to_api_mapping[op_snake]
        VALIDATED_OPS[f"{service}:{op}"] = VALIDATED_OPS.get(f"{service}:{op}", 0) + 1
        errs = enum_errors(response, c.meta.service_model.operation_model(op).output_shape)
        if errs:
            raise AssertionError("response enum violation: " + "; ".join(errs))
        self.stubbers[service].add_response(op_snake, response, expected)

    def add_stream(self, service, op_snake, member, events, extra=None, expected=None):
        c = self.client(service)
        op_model = c.meta.service_model.operation_model(c.meta.method_to_api_mapping[op_snake])
        shape = op_model.output_shape.members[member]
        for ev in events:   # each event must be a valid member of the event stream
            report = ParamValidator().validate(ev, shape)
            if report.has_errors():
                raise AssertionError(report.generate_report())
            errs = enum_errors(ev, shape)
            if errs:
                raise AssertionError("event enum violation: " + "; ".join(errs))
            EVENTS_VALIDATED["count"] += 1
        self.event_queue.setdefault(op_model.name, []).append((member, events))
        self.add(service, op_snake, {member: {}, **(extra or {})}, expected)

    def _inject_events(self, parsed=None, model=None, **_):
        q = self.event_queue.get(model.name) if model is not None else None
        if q:
            member, events = q.pop(0)
            parsed[member] = list(events)

    def verify(self):
        for s in self.stubbers.values():
            s.assert_no_pending_responses()


@pytest.fixture
def stubs():
    s = Stubs()
    yield s
    s.verify()


def pytest_sessionfinish(session, exitstatus):
    tr = session.config.pluginmanager.get_plugin("terminalreporter")
    stats = {k: len(v) for k, v in (tr.stats.items() if tr else []) if k in ("passed", "failed", "error", "skipped")}
    lint = {"available": False}
    cfn = Path(sys.executable).with_name("cfn-lint")
    tmpl = HERE.parent / "sample" / "infra" / "template.yaml"
    if cfn.exists():
        p = subprocess.run([str(cfn), "-r", REGION, "--format", "json", "--", str(tmpl)],
                           capture_output=True, text=True)
        findings = json.loads(p.stdout or "[]")
        lint = {"available": True, "version": subprocess.run([str(cfn), "--version"], capture_output=True,
                                                             text=True).stdout.strip(),
                "exit_code": p.returncode,
                "errors": sum(1 for f in findings if f["Level"] == "Error"),
                "warnings": sum(1 for f in findings if f["Level"] == "Warning"),
                "warning_rules": sorted({f["Rule"]["Id"] for f in findings if f["Level"] == "Warning"}),
                "warning_messages": sorted({f["Message"] for f in findings if f["Level"] == "Warning"})}
    out = {"boto3": boto3.__version__, "botocore": botocore.__version__,
           "python": sys.version.split()[0], "pytest_exit_status": int(exitstatus),
           "tests": stats, "validated_operations": dict(sorted(VALIDATED_OPS.items())),
           "stream_events_validated": EVENTS_VALIDATED["count"],
           "enum_values_checked": ENUM_CHECKS["values_checked"],
           "validation_layers": ["botocore ParamValidator on every request (types, required, unknown keys, min/max)",
                                 "Stubber output-shape validation on every canned response",
                                 "ParamValidator on every canned event-stream event",
                                 "strict enum membership on requests, responses and events (harness)"],
           "cfn_lint": lint}
    (HERE / "test_results.json").write_text(json.dumps(out, indent=2) + "\n")
