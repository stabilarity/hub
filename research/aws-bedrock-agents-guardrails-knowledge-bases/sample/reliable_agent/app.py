"""CLI entry point.  Examples:
  python -m reliable_agent.app ask "How long do refunds take?"
  python -m reliable_agent.app rag "What is the P1 response time?"
"""
import argparse
import uuid

import boto3

from .config import Config
from .harness_agent import SupportAgent
from . import kb, classic_agent


def _approve(request: dict) -> bool:
    return input(f"Approve {request}? [y/N] ").strip().lower() == "y"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ask", "rag", "classic"])
    ap.add_argument("question")
    args = ap.parse_args()
    cfg = Config.from_env()
    runtime = boto3.client("bedrock-runtime", region_name=cfg.region)
    agent_runtime = boto3.client("bedrock-agent-runtime", region_name=cfg.region)
    if args.mode == "rag":
        a = kb.answer_with_citations(agent_runtime, cfg, args.question)
        print(a.text, "\nSources:", a.sources)
    elif args.mode == "classic":
        print(classic_agent.invoke(agent_runtime, cfg, str(uuid.uuid4()), args.question, "demo-user", _approve))
    else:
        agentcore = boto3.client("bedrock-agentcore", region_name=cfg.region)
        agent = SupportAgent(cfg, runtime, agentcore, agent_runtime, _approve)
        r = agent.ask(args.question, str(uuid.uuid4()))
        print(f"[{r.status}] {r.answer}\nSources: {r.sources}\nReasons: {r.reasons}")


if __name__ == "__main__":
    main()
