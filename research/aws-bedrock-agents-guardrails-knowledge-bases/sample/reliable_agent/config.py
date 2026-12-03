"""All settings come from environment variables (the CloudFormation stack outputs)."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    region: str
    guardrail_id: str
    guardrail_version: str
    knowledge_base_id: str
    harness_arn: str = ""
    generation_model_arn: str = ""      # used by RetrieveAndGenerate
    classic_agent_id: str = ""          # only for existing Agents Classic accounts
    classic_agent_alias_id: str = ""
    grounding_threshold: float = 0.75   # app-side floor, mirrors the guardrail
    relevance_threshold: float = 0.5
    top_k: int = 5
    max_turns: int = 4                  # client-side cap on tool round trips
    max_iterations: int = 6             # server-side cap on the harness loop

    @classmethod
    def from_env(cls) -> "Config":
        e = os.environ
        return cls(
            region=e.get("AWS_REGION", "us-east-1"),
            guardrail_id=e["GUARDRAIL_ID"],
            guardrail_version=e.get("GUARDRAIL_VERSION", "1"),
            knowledge_base_id=e["KNOWLEDGE_BASE_ID"],
            harness_arn=e.get("HARNESS_ARN", ""),
            generation_model_arn=e.get("GENERATION_MODEL_ARN", ""),
            classic_agent_id=e.get("CLASSIC_AGENT_ID", ""),
            classic_agent_alias_id=e.get("CLASSIC_AGENT_ALIAS_ID", ""),
        )
