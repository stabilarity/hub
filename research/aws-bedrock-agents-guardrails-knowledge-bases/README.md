# AWS Bedrock Agents, Guardrails and Knowledge Bases: a source-coded reliability analysis

**Question.** Which agent and LLM-application failure modes do Amazon Bedrock's managed controls
(Guardrails, Knowledge Bases, Agents Classic / AgentCore) mitigate natively, which do they leave to the
application, what workloads is Bedrock best suited for, and what does a guarded, grounded agent cost?

**Method (docs-only).** No AWS account was used and nothing was executed against AWS. Every product
fact was read from the live AWS documentation and pricing pages on **2026-12-03** and is stored with
its URL in `data/`. The sample project is verified offline (botocore `Stubber` against the real
service models + `cfn-lint`).

## Contents

| Path | What it is |
|---|---|
| `sample/` | Minimal reference app: Knowledge Base retrieval with citations, standalone `ApplyGuardrail` (input, output, contextual grounding), agent loop on the AgentCore harness with inline-function tools and human approval, an `InvokeAgent` path for existing Agents Classic accounts, CloudFormation template. See `sample/README.md`. |
| `tests/` | Offline verification: 20 pytest tests; every call goes through a real boto3 1.44.18 client, is validated by botocore and answered by `Stubber`; canned responses and event-stream events are validated against the output shapes; enum values are checked strictly; 4 negative controls prove the harness rejects bad calls. Writes `tests/test_results.json`. |
| `data/failure_modes.csv` | 24 failure modes: OWASP Top 10 for LLM Applications 2025 (LLM01-LLM10) and the 14 MAST modes (FM-1.1-FM-3.3) with their published prevalence. |
| `data/controls.csv` | 14 Bedrock controls and the doc page defining each. |
| `data/coverage_cells.csv` | 38 coded (failure mode, control) cells: level (full / partial / app), justification, source URL. Uncoded cells mean "no control found". |
| `data/platform_facts.csv` | Quotas and limits (Guardrails, Knowledge Bases, managed KB, Agents Classic, AgentCore) with source URLs. |
| `data/prices.csv` | Official prices (us-east-1 selector), read 2026-12-03. |
| `data/scenario_rubric.json` | 10 capability dimensions scored 0-2 for Bedrock and a self-hosted open-source stack, each score with a source, and weights for 6 scenarios. |
| `data/workload_assumptions.json` | Our estimates for one request of the sample app (tokens, characters, runtime seconds). |
| `analysis.py` | Computes everything below, writes `results.json` and `charts/chart1-5.png`. |

## Coding rules

- **full**: a native, configurable, runtime-enforced Bedrock control is designed for this failure mode.
  It does not mean "solved": adaptive attacks bypass most published defences.
- **partial**: a native control addresses a sub-case, only detects, or only bounds the damage.
- **app**: the docs assign it to the customer, or Bedrock only supplies building blocks (logs, traces).
- **none**: no relevant control found in the pages read.
- A failure mode's overall level is the best level over all controls.

## Key results (from `results.json`)

- Coverage of 24 failure modes: full 3, partial 16, app 3, none 2.
  OWASP: 3 full / 6 partial / 1 app. MAST: 0 full / 10 partial / 2 app / 2 none.
  Weighted by MAST's observed prevalence: 77.9% partial, 19.4% app, 2.7% none.
- Scenario fit (Bedrock vs self-hosted): Regulated RAG assistant 88.9 vs 52.8; Internal tool-calling agent 90.0 vs 53.3; Multi-agent supervisor system 79.2 vs 66.7; High-QPS low-latency app 77.8 vs 66.7; Air-gapped / on-premises 69.2 vs 65.4; Multi-cloud portability 77.3 vs 68.2.
  Air-gapped is a hard blocker for Bedrock. 5 of 103 single-weight perturbations change a winner.
- Cost per 1,000 requests: Nova 2 Lite + KB on S3 Vectors USD 3.422 (guardrails 46.8%); Nova 2 Lite + Managed KB USD 4.418 (guardrails 36.2%); Claude Sonnet 4.6 + KB on S3 Vectors USD 15.525 (guardrails 10.3%); Claude Sonnet 4.6 + Managed KB USD 16.521 (guardrails 9.7%).
- Default-quota ceiling for the sample: 13.25 requests/s, set by Contextual grounding text units (adjustable); first fixed limit: KB Retrieve (customer-managed KB) (20 req/s).

## Run

```bash
python3 analysis.py                       # matplotlib only; reads data/, writes results.json + charts/
python3 -m venv .venv && .venv/bin/pip install -r sample/requirements-dev.txt
.venv/bin/python -m pytest -q tests       # offline; writes tests/test_results.json
python3 analysis.py                       # re-run to merge the test results into results.json
```

## Charts

1. `chart1.png` coverage heatmap, 24 failure modes x 14 controls.
2. `chart2.png` coverage level shares: OWASP vs MAST vs MAST weighted by prevalence.
3. `chart3.png` scenario fit, Bedrock vs self-hosted open-source stack.
4. `chart4.png` cost per 1,000 requests by model and retrieval option.
5. `chart5.png` default-quota throughput ceiling per component.

## Limitations

Docs-only: no latency or accuracy was measured on AWS. Coverage levels and scenario scores are our
coding of documented capabilities, with every cell traceable to a URL; a reviewer may code borderline
cells differently. Token counts, runtime seconds and request shape in the cost model are estimates.
Prices and quotas change; re-read the pages before relying on them.
