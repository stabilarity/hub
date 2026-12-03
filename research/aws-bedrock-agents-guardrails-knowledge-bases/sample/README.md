# Reliable support agent on Amazon Bedrock (minimal reference app)

A teaching-sized app (about 370 lines of Python plus one CloudFormation template) that shows how
Amazon Bedrock **Knowledge Bases**, **Guardrails** and an **agent loop** fit together so that the agent
answers only from your documents, refuses when it cannot ground an answer, and asks a human before
it causes a side effect.

```
user question
  -> ApplyGuardrail (INPUT)            content filters, prompt attack, denied topic, words, PII
  -> AgentCore harness (InvokeHarness) model loop, tools pinned with allowedTools
       search_kb     (inline function) -> Knowledge Base Retrieve (metadata filter, sources)
       create_ticket (inline function) -> human approval callback (return of control)
  -> ApplyGuardrail (OUTPUT)           same policies + contextual grounding vs retrieved passages
  -> answer with sources, or a refusal
```

| File | What it teaches |
|---|---|
| `infra/template.yaml` | Guardrail + version, S3 Vectors bucket/index, Knowledge Base + S3 data source, AgentCore harness with two inline-function tools; optional Agents Classic agent (`CreateClassicAgent=true`) |
| `reliable_agent/guard.py` | Standalone `ApplyGuardrail` on input and output; contextual grounding with `grounding_source` / `query` / `guard_content` qualifiers; an app-side score floor |
| `reliable_agent/kb.py` | `Retrieve` with a metadata filter; `RetrieveAndGenerate` with a guardrail and a "no citation, no answer" rule |
| `reliable_agent/harness_agent.py` | `InvokeHarness` loop, stream parsing, inline functions, human approval, refusal paths |
| `reliable_agent/classic_agent.py` | `InvokeAgent` with `sessionAttributes`, trace, return of control and user confirmation (existing Agents Classic accounts only) |
| `reliable_agent/app.py` | CLI: `ask` (harness agent), `rag` (RetrieveAndGenerate), `classic` |
| `docs/` | Two tiny documents plus `.metadata.json` files used for metadata filtering |

## Important: Agents Classic vs AgentCore

Amazon Bedrock Agents is now **Agents Classic**. It is closed to new customers from **July 30, 2026**
and is in maintenance mode; AWS recommends migrating to **Amazon Bedrock AgentCore**
(https://docs.aws.amazon.com/bedrock/latest/userguide/agents-classic-maintenance-mode.html).
This sample therefore runs its agent on the **AgentCore harness** (GA). The Agents Classic resources
and `classic_agent.py` are included only for accounts that already use Agents Classic.

## Prerequisites

- An AWS account and Region where Bedrock Knowledge Bases, Guardrails, S3 Vectors and the
  AgentCore harness are available (the template was linted for `us-east-1`).
- Python 3.10+ and `pip install -r requirements.txt` (boto3 1.44.18 or newer: older boto3 releases
  lack `InvokeHarness`).
- Model access: many models are enabled by default with the right AWS Marketplace permissions;
  some need account-level activation, and Anthropic models earlier than Claude Opus 4.7 need the
  first-time-use form (https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html).
  The default model is `global.amazon.nova-2-lite-v1:0`; embeddings use `amazon.titan-embed-text-v2:0`.
- IAM permission to create IAM roles (`CAPABILITY_IAM`).

## Deploy

```bash
aws cloudformation deploy --stack-name reliable-agent \
  --template-file infra/template.yaml --capabilities CAPABILITY_IAM
aws cloudformation describe-stacks --stack-name reliable-agent --query "Stacks[0].Outputs"

# upload the documents and index them
aws s3 cp docs/ s3://<DocsBucketName>/ --recursive
aws bedrock-agent start-ingestion-job --knowledge-base-id <KnowledgeBaseId> --data-source-id <DataSourceId>

export GUARDRAIL_ID=<GuardrailId> GUARDRAIL_VERSION=<GuardrailVersion>
export KNOWLEDGE_BASE_ID=<KnowledgeBaseId> HARNESS_ARN=<HarnessArn>
export GENERATION_MODEL_ARN=arn:aws:bedrock:us-east-1:<account>:inference-profile/global.amazon.nova-2-lite-v1:0
python -m reliable_agent.app ask "How long do refunds take for the backup product?"
python -m reliable_agent.app rag "What is the first response time for a P1 ticket?"
```

## Cost warning

Everything here is pay-per-use, but not free: model tokens, Guardrails text units (content filters
and denied topics USD 0.15, sensitive information USD 0.10, contextual grounding USD 0.10 per 1,000
text units as of 2026-12-03), Knowledge Base retrieval, S3 Vectors storage and queries, and AgentCore
Runtime CPU/memory. The research directory's `analysis.py` estimates USD 3.42 per 1,000 requests with
Nova 2 Lite and USD 15.53 with Claude Sonnet 4.6 for this app's assumed request shape.

## Teardown

```bash
aws s3 rm s3://<DocsBucketName>/ --recursive
aws cloudformation delete-stack --stack-name reliable-agent
```
Check the console afterwards for leftover log groups under `/aws/bedrock-agentcore/`.

## Offline verification

No AWS account is needed to check the code: `../tests/` stubs every call with `botocore.stub.Stubber`
against the real service models and lints the template with `cfn-lint`.

```bash
pip install -r requirements-dev.txt
python -m pytest -q ../tests
```
