"""AWS Bedrock Agents, Guardrails and Knowledge Bases: a source-coded reliability analysis.

Runs offline and deterministically:  python3 analysis.py
Inputs (all committed under data/, every row carries the URL it came from):
  failure_modes.csv      24 failure modes: OWASP Top 10 for LLM Applications 2025 + MAST (14 modes)
  controls.csv           14 Bedrock controls
  coverage_cells.csv     coded (failure mode, control) cells with level, justification, URL
  platform_facts.csv     quotas and limits read from the AWS docs on 2026-12-03
  prices.csv             official prices read on 2026-12-03
  scenario_rubric.json   capability scores (with sources) and scenario weights
  workload_assumptions.json   our estimates for the sample app's average request
  ../tests/test_results.json  output of the offline Stubber test suite (merged if present)
Outputs: results.json and charts/chart1.png ... chart5.png
"""
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA, CHARTS = HERE / "data", HERE / "charts"
CHARTS.mkdir(exist_ok=True)

LEVELS = ["full", "partial", "app", "none"]
RANK = {"none": 0, "app": 1, "partial": 2, "full": 3}
LEVEL_LABEL = {"full": "Native control", "partial": "Partial", "app": "App responsibility", "none": "None found"}
COLOR = {"full": "#2e7d32", "partial": "#f9a825", "app": "#bbb", "none": "#c62828"}
INK, MUTED, GRID = "#111", "#555", "#ddd"
SOURCE_NOTE = "Source: stabilarity/hub research/aws-bedrock-agents-guardrails-knowledge-bases, AWS docs read 2026-12-03"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "figure.facecolor": "#fff", "axes.facecolor": "#fff", "savefig.facecolor": "#fff"})


def read_csv(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


def finish(fig, path):
    fig.text(0.01, 0.01, SOURCE_NOTE, fontsize=8, color=MUTED)
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- 1. coverage
modes = read_csv("failure_modes.csv")
controls = read_csv("controls.csv")
cells = read_csv("coverage_cells.csv")
ctrl_ids = [c["id"] for c in controls]
mode_ids = [m["id"] for m in modes]
assert {c["failure_id"] for c in cells} <= set(mode_ids)
assert {c["control_id"] for c in cells} <= set(ctrl_ids)
assert all(c["source_url"].startswith("https://") for c in cells)

grid = {(m, c): "none" for m in mode_ids for c in ctrl_ids}
for c in cells:
    grid[(c["failure_id"], c["control_id"])] = c["level"]

overall = {}
for m in mode_ids:
    best = max((grid[(m, c)] for c in ctrl_ids), key=lambda lv: RANK[lv])
    overall[m] = best


def tally(ids, weights=None):
    out = {lv: 0.0 for lv in LEVELS}
    for i in ids:
        out[overall[i]] += weights[i] if weights else 1
    return out


owasp_ids = [m["id"] for m in modes if m["taxonomy"].startswith("OWASP")]
mast_ids = [m["id"] for m in modes if m["taxonomy"] == "MAST"]
prev = {m["id"]: float(m["mast_prevalence_pct"]) for m in modes if m["taxonomy"] == "MAST"}
prev_total = sum(prev.values())
prev_norm = {k: 100 * v / prev_total for k, v in prev.items()}

all_counts = tally(mode_ids)
owasp_counts = tally(owasp_ids)
mast_counts = tally(mast_ids)
mast_weighted = tally(mast_ids, prev_norm)

control_breadth = {c: sum(1 for m in mode_ids if grid[(m, c)] in ("full", "partial")) for c in ctrl_ids}
layer_of = {c["id"]: c["layer"] for c in controls}

coverage = {
    "n_failure_modes": len(mode_ids), "n_controls": len(ctrl_ids), "n_coded_cells": len(cells),
    "overall_level_by_mode": overall,
    "counts_all": {k: int(v) for k, v in all_counts.items()},
    "counts_owasp": {k: int(v) for k, v in owasp_counts.items()},
    "counts_mast": {k: int(v) for k, v in mast_counts.items()},
    "share_all_pct": {k: round(100 * v / len(mode_ids), 1) for k, v in all_counts.items()},
    "at_least_partial_all": int(all_counts["full"] + all_counts["partial"]),
    "at_least_partial_owasp": int(owasp_counts["full"] + owasp_counts["partial"]),
    "at_least_partial_mast": int(mast_counts["full"] + mast_counts["partial"]),
    "mast_prevalence_sum_pct_as_published": round(prev_total, 2),
    "mast_prevalence_weighted_pct": {k: round(v, 1) for k, v in mast_weighted.items()},
    "mast_prevalence_weighted_at_least_partial_pct": round(mast_weighted["full"] + mast_weighted["partial"], 1),
    "control_breadth_full_or_partial": control_breadth,
    "full_modes": [m for m in mode_ids if overall[m] == "full"],
    "none_modes": [m for m in mode_ids if overall[m] == "none"],
    "app_modes": [m for m in mode_ids if overall[m] == "app"],
    "cells_by_level": {lv: sum(1 for c in cells if c["level"] == lv) for lv in ("full", "partial", "app")},
}

# Chart 1: heatmap
names = {m["id"]: f'{m["id"]} {m["name"]}' for m in modes}
fig, ax = plt.subplots(figsize=(12, 10))
for i, m in enumerate(mode_ids):
    for j, c in enumerate(ctrl_ids):
        lv = grid[(m, c)]
        face = COLOR[lv] if lv != "none" else "#f9f9f9"
        ax.add_patch(plt.Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, facecolor=face, edgecolor="#fff"))
    ax.add_patch(plt.Rectangle((len(ctrl_ids) + 0.3, i + 0.04), 0.92, 0.92, facecolor=COLOR[overall[m]], edgecolor=INK, lw=0.6))
ax.set_xlim(0, len(ctrl_ids) + 1.3)
ax.set_ylim(len(mode_ids), 0)
ax.set_xticks([j + 0.5 for j in range(len(ctrl_ids))] + [len(ctrl_ids) + 0.76])
ax.set_xticklabels(ctrl_ids + ["OVERALL"], rotation=60, ha="right", fontsize=9)
ax.set_yticks([i + 0.5 for i in range(len(mode_ids))])
ax.set_yticklabels([names[m] for m in mode_ids], fontsize=9)
ax.axhline(len(owasp_ids), color=INK, lw=1.2)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.legend(handles=[Patch(facecolor=COLOR[lv], label=LEVEL_LABEL[lv]) for lv in ("full", "partial", "app")]
          + [Patch(facecolor="#f9f9f9", edgecolor=GRID, label="Cell: no control (overall red = none at all)")],
          loc="upper center", bbox_to_anchor=(0.45, 1.07), ncol=4, frameon=False, fontsize=9)
ax.set_title("Which Bedrock control mitigates which failure mode (24 modes x 14 controls)", pad=34, fontsize=13, color=INK)
ax.set_xlabel("Bedrock control (Guardrails GR_, Knowledge Bases KB_, Agents AG_, AgentCore AC_, platform)")
fig.subplots_adjust(left=0.31, right=0.98, top=0.9, bottom=0.17)
finish(fig, CHARTS / "chart1.png")

# Chart 2: stacked share by taxonomy
groups = [("OWASP LLM Top 10\n(10 modes, count)", owasp_counts, len(owasp_ids)),
          ("MAST multi-agent\n(14 modes, count)", mast_counts, len(mast_ids)),
          ("MAST weighted by\nobserved prevalence", mast_weighted, 100.0)]
fig, ax = plt.subplots(figsize=(11, 6))
for gi, (label, cnt, tot) in enumerate(groups):
    left = 0.0
    for lv in LEVELS:
        w = 100 * cnt[lv] / tot
        if w <= 0:
            continue
        ax.barh(gi, w, left=left, color=COLOR[lv], edgecolor="#fff", linewidth=2, height=0.6)
        if w >= 6:
            ax.text(left + w / 2, gi, f"{w:.1f}%", ha="center", va="center", fontsize=10,
                    color="#fff" if lv in ("full", "none") else INK)
        left += w
ax.set_yticks(range(len(groups)))
ax.set_yticklabels([g[0] for g in groups])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Share of failure modes (%) by best available Bedrock control")
ax.set_title("Bedrock covers security failures far better than multi-agent coordination failures", fontsize=13, color=INK)
ax.legend(handles=[Patch(facecolor=COLOR[lv], label=LEVEL_LABEL[lv]) for lv in LEVELS],
          loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=4, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.subplots_adjust(left=0.2, right=0.97, top=0.9, bottom=0.25)
finish(fig, CHARTS / "chart2.png")

# ---------------------------------------------------------------- 2. scenario fit
rub = json.loads((DATA / "scenario_rubric.json").read_text())
dims = {d["id"]: d for d in rub["dimensions"]}
fit = {}
for sc in rub["scenarios"]:
    w = sc["weights"]
    denom = sum(2 * v for v in w.values())
    row = {}
    for opt in ("bedrock", "oss"):
        num = sum(w[k] * dims[k][opt] for k in w)
        blockers = [k for k, v in w.items() if v == 3 and dims[k][opt] == 0]
        row[opt] = {"fit_pct": round(100 * num / denom, 1), "hard_blockers": blockers}
    row["winner"] = "bedrock" if (row["bedrock"]["fit_pct"] > row["oss"]["fit_pct"] and not row["bedrock"]["hard_blockers"]) else (
        "oss" if row["oss"]["fit_pct"] > row["bedrock"]["fit_pct"] or row["bedrock"]["hard_blockers"] else "tie")
    row["margin_pts"] = round(row["bedrock"]["fit_pct"] - row["oss"]["fit_pct"], 1)
    row["name"] = sc["name"]
    fit[sc["id"]] = row

# Sensitivity: perturb every non-zero weight by +-1 (clamped 0..3), one at a time; count winner flips.
flips, trials, flipped = 0, 0, []
for sc in rub["scenarios"]:
    base = fit[sc["id"]]["winner"]
    for k in sc["weights"]:
        for d in (-1, 1):
            w = dict(sc["weights"])
            w[k] = min(3, max(0, w[k] + d))
            if w[k] == sc["weights"][k]:
                continue
            denom = sum(2 * v for v in w.values())
            b = 100 * sum(w[x] * dims[x]["bedrock"] for x in w) / denom
            o = 100 * sum(w[x] * dims[x]["oss"] for x in w) / denom
            bb = [x for x, v in w.items() if v == 3 and dims[x]["bedrock"] == 0]
            win = "bedrock" if (b > o and not bb) else ("oss" if (o > b or bb) else "tie")
            trials += 1
            if win != base:
                flips += 1
                flipped.append(f"{sc['id']}:{k}{d:+d}->{win}")
scenario = {"fit": fit, "sensitivity": {"weight_perturbations": trials, "winner_flips": flips, "flipped": flipped},
            "capability_totals": {"bedrock": sum(d["bedrock"] for d in rub["dimensions"]),
                                  "oss": sum(d["oss"] for d in rub["dimensions"]),
                                  "max": 2 * len(rub["dimensions"])}}

fig, ax = plt.subplots(figsize=(12, 6))
ids = [s["id"] for s in rub["scenarios"]]
xs = range(len(ids))
bw = 0.38
for k, (opt, col, lab) in enumerate((("bedrock", INK, "Amazon Bedrock managed stack"),
                                      ("oss", "#bbb", "Self-hosted open-source stack"))):
    vals = [fit[i][opt]["fit_pct"] for i in ids]
    xpos = [x + (k - 0.5) * (bw + 0.02) for x in xs]
    ax.bar(xpos, vals, width=bw, color=col, label=lab)
    for x, v, i in zip(xpos, vals, ids):
        tag = " (blocked)" if fit[i][opt]["hard_blockers"] else ""
        ax.text(x, v + 1.2, f"{v:.0f}{tag}", ha="center", fontsize=9, color=INK)
ax.set_xticks(list(xs))
ax.set_xticklabels([fit[i]["name"].replace(" ", "\n", 1) for i in ids], fontsize=10)
ax.set_ylabel("Weighted fit score (0-100)")
ax.set_ylim(0, 105)
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper right")
ax.set_title("Where Bedrock fits: documented capability scores weighted by scenario needs", fontsize=13, color=INK)
fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.18)
finish(fig, CHARTS / "chart3.png")

# ---------------------------------------------------------------- 3. cost model
P = {r["id"]: float(r["price_usd"]) for r in read_csv("prices.csv")}
W = json.loads((DATA / "workload_assumptions.json").read_text())
cpt = W["chars_per_token"]
passage_chars = W["passages_k"] * W["passage_tokens"] * cpt
tu = lambda chars: math.ceil(chars / 1000)  # noqa: E731  1 text unit = up to 1,000 characters
text_units = {
    "input_check_per_policy": tu(W["question_chars"]),
    "output_check_per_policy": tu(W["answer_chars"]),
    "grounding": tu(passage_chars + W["question_chars"] + W["answer_chars"]),
}
answer_tokens = W["answer_chars"] // cpt
in_tokens = W["call1_input_tokens"] + (W["call1_input_tokens"] + W["call1_output_tokens"]
                                       + W["passages_k"] * W["passage_tokens"] + W["call2_extra_input_tokens"])
out_tokens = W["call1_output_tokens"] + answer_tokens

per_req = {}
per_req["guardrails"] = (
    (text_units["input_check_per_policy"] + text_units["output_check_per_policy"]) * (P["gr_content"] + P["gr_topic"] + P["gr_pii"] + P["gr_word"]) / 1000
    + text_units["grounding"] * P["gr_ground"] / 1000)
per_req["guardrails_grounding_only"] = text_units["grounding"] * P["gr_ground"] / 1000
per_req["retrieval_s3_vectors"] = (W["query_embedding_tokens"] * P["titan_embed_v2"] / 1e6
                                   + P["s3v_query"] / 1e6
                                   + W["corpus_vectors"] * W["vector_bytes_processed"] / 1e12 * P["s3v_processed"])
per_req["retrieval_managed_kb"] = P["mkb_retrieve"] / 1000
per_req["agentcore_runtime"] = (W["runtime_vcpu_seconds_per_request"] / 3600 * P["ac_cpu"]
                                + W["runtime_session_gb"] * W["runtime_session_seconds"] / 3600 * P["ac_mem"]
                                + W["stm_kb_per_request"] / 1e6 * P["ac_stm_ingest"])
per_req["model_nova2lite"] = in_tokens * P["nova2lite_in"] / 1e6 + out_tokens * P["nova2lite_out"] / 1e6
per_req["model_sonnet46"] = in_tokens * P["sonnet46_in"] / 1e6 + out_tokens * P["sonnet46_out"] / 1e6
s3v_storage_month = W["corpus_vectors"] * W["vector_bytes_stored"] / 1e9 * P["s3v_storage"]
mkb_storage_month = W["managed_kb_raw_gb"] * P["mkb_storage"]

cost_rows = []
for model_key, model_name in (("model_nova2lite", "Amazon Nova 2 Lite"), ("model_sonnet46", "Claude Sonnet 4.6")):
    for rpd in W["traffic_requests_per_day"]:
        n = rpd * W["days_per_month"]
        comp = {"model": per_req[model_key] * n, "guardrails": per_req["guardrails"] * n,
                "retrieval": per_req["retrieval_s3_vectors"] * n + s3v_storage_month,
                "agentcore_runtime": per_req["agentcore_runtime"] * n}
        total = sum(comp.values())
        cost_rows.append({"model": model_name, "requests_per_day": rpd, "requests_per_month": n,
                          "components_usd": {k: round(v, 2) for k, v in comp.items()},
                          "total_usd_month": round(total, 2),
                          "guardrails_share_pct": round(100 * comp["guardrails"] / total, 1),
                          "grounding_share_of_guardrails_pct": round(100 * per_req["guardrails_grounding_only"] / per_req["guardrails"], 1),
                          "cost_per_1000_requests_usd": round(1000 * total / n, 3),
                          "managed_kb_alternative_total_usd_month": round(
                              total - comp["retrieval"] + per_req["retrieval_managed_kb"] * n + mkb_storage_month, 2)})

cost = {"region": "us-east-1 price selector (global cross-Region inference for models)", "prices_read_on": "2026-12-03",
        "tokens_per_request": {"input": in_tokens, "output": out_tokens}, "text_units_per_request": text_units,
        "per_request_usd": {k: round(v, 6) for k, v in per_req.items()},
        "s3_vectors_storage_usd_month": round(s3v_storage_month, 4), "managed_kb_storage_usd_month": round(mkb_storage_month, 2),
        "monthly": cost_rows}

variants = []
for model_key, model_name in (("model_nova2lite", "Nova 2 Lite"), ("model_sonnet46", "Claude Sonnet 4.6")):
    for ret_key, ret_name in (("retrieval_s3_vectors", "KB on S3 Vectors"), ("retrieval_managed_kb", "Managed KB")):
        comp = {"model": per_req[model_key], "guardrails": per_req["guardrails"],
                "agentcore_runtime": per_req["agentcore_runtime"], "retrieval": per_req[ret_key]}
        variants.append({"label": f"{model_name}\n{ret_name}", "per_1000_usd": {k: round(1000 * v, 3) for k, v in comp.items()},
                         "total_per_1000_usd": round(1000 * sum(comp.values()), 3),
                         "guardrails_share_pct": round(100 * comp["guardrails"] / sum(comp.values()), 1)})
cost["variants_per_1000_requests"] = variants
fig, ax = plt.subplots(figsize=(12, 6.2))
comp_keys = [("model", "Model tokens", INK, None), ("guardrails", "Guardrails (6 policy checks incl. grounding)", "#555", None),
             ("agentcore_runtime", "AgentCore Runtime (our estimate)", "#bbb", "//"), ("retrieval", "Retrieval (Retrieve, embeddings, vector store)", "#ddd", None)]
for i, v in enumerate(variants):
    bottom = 0.0
    for k, lab, col, hatch in comp_keys:
        ax.bar(i, v["per_1000_usd"][k], bottom=bottom, color=col, edgecolor="#fff", linewidth=2, hatch=hatch,
               label=lab if i == 0 else None, width=0.6)
        bottom += v["per_1000_usd"][k]
    ax.text(i, bottom + 0.25, f"${v['total_per_1000_usd']:.2f} per 1,000\nguardrails {v['guardrails_share_pct']:.0f}%",
            ha="center", fontsize=9, color=INK)
ax.set_xticks(range(len(variants)))
ax.set_xticklabels([v["label"] for v in variants], fontsize=10)
ax.set_ylabel("USD per 1,000 requests")
ax.set_ylim(0, max(v["total_per_1000_usd"] for v in variants) * 1.3)
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.legend(frameon=False, loc="upper left", fontsize=9)
months = ", ".join(f"{r['requests_per_day']:,}/day: ${r['total_usd_month']:,.0f}" for r in cost_rows if r["model"] == "Amazon Nova 2 Lite")
ax.text(0.99, 0.97, "Monthly, Nova 2 Lite + S3 Vectors\n" + months.replace(", ", "\n"), transform=ax.transAxes,
        ha="right", va="top", fontsize=9, color=INK)
ax.set_title("Sample app cost per 1,000 requests by model and retrieval option (us-east-1, 2026-12-03)", fontsize=13, color=INK)
fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.14)
finish(fig, CHARTS / "chart4.png")

# ---------------------------------------------------------------- 4. throughput ceilings
F = {r["id"]: r for r in read_csv("platform_facts.csv")}
fv = lambda k: float(F[k]["value"])  # noqa: E731
ceil_items = [
    ("ApplyGuardrail requests (2 per request)", fv("applyguardrail_rps_us_east_1") / W["applyguardrail_calls_per_request"], F["applyguardrail_rps_us_east_1"]["adjustable"]),
    ("Content filter text units", fv("gr_content_tu_s") / (text_units["input_check_per_policy"] + text_units["output_check_per_policy"]), F["gr_content_tu_s"]["adjustable"]),
    ("Denied topic text units", fv("gr_topic_tu_s") / (text_units["input_check_per_policy"] + text_units["output_check_per_policy"]), F["gr_topic_tu_s"]["adjustable"]),
    ("Sensitive information text units", fv("gr_pii_tu_s") / (text_units["input_check_per_policy"] + text_units["output_check_per_policy"]), F["gr_pii_tu_s"]["adjustable"]),
    ("Contextual grounding text units", fv("gr_ground_tu_s") / text_units["grounding"], F["gr_ground_tu_s"]["adjustable"]),
    ("KB Retrieve (customer-managed KB)", fv("kb_retrieve_rps") / W["retrieve_calls_per_request"], F["kb_retrieve_rps"]["adjustable"]),
    ("Managed KB Retrieve per KB", fv("managed_kb_retrieve_rpm_per_kb") / 60 / W["retrieve_calls_per_request"], F["managed_kb_retrieve_rpm_per_kb"]["adjustable"]),
]
ceil_items.sort(key=lambda x: x[1])
sample_items = [c for c in ceil_items if not c[0].startswith("Managed KB")]  # the sample uses a customer-managed KB
binding = sample_items[0]
throughput = {"default_quota_ceilings_req_per_s": {n: round(v, 2) for n, v, _ in ceil_items},
              "adjustable": {n: a for n, _, a in ceil_items},
              "binding_constraint": binding[0], "binding_req_per_s": round(binding[1], 2),
              "binding_req_per_day": int(binding[1] * 86400),
              "max_avg_req_per_day_at_peak_to_avg": int(binding[1] * 86400 / W["peak_to_average"]),
              "peak_to_average_assumed": W["peak_to_average"],
              "first_non_adjustable": next(n for n, _, a in sample_items if a == "No"),
              "managed_kb_alternative_ceiling_req_per_s": round(fv("managed_kb_retrieve_rpm_per_kb") / 60, 2),
              "note": "binding constraint computed over the sample's own components (customer-managed KB on S3 Vectors)"}

fig, ax = plt.subplots(figsize=(11, 5.6))
ys = range(len(ceil_items))
ax.barh(list(ys), [v for _, v, _ in ceil_items], color=["#555" if a == "Yes" else INK for *_, a in ceil_items], height=0.55)
for y, (n, v, a) in zip(ys, ceil_items):
    ax.text(v + 2, y, f"{v:.1f} req/s{'' if a == 'Yes' else '  (not adjustable)'}", va="center", fontsize=9, color=INK)
ax.set_yticks(list(ys))
ax.set_yticklabels([n for n, *_ in ceil_items], fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("Sustained sample-app requests per second allowed by the default quota (us-east-1)")
ax.set_xlim(0, max(v for _, v, _ in ceil_items) * 1.3)
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(handles=[Patch(facecolor="#555", label="Adjustable quota"), Patch(facecolor=INK, label="Fixed quota")],
          frameon=False, loc="upper right")
ax.set_title("Default-quota throughput ceiling per component for one sample-app request", fontsize=13, color=INK)
fig.subplots_adjust(left=0.29, right=0.97, top=0.9, bottom=0.15)
finish(fig, CHARTS / "chart5.png")

# ---------------------------------------------------------------- results.json
tests_path = HERE / "tests" / "test_results.json"
results = {
    "title": "AWS Bedrock Agents, Guardrails and Knowledge Bases: a source-coded reliability analysis",
    "method": "documentation analysis (no AWS account calls) + offline-verified sample project",
    "docs_read_on": "2026-12-03",
    "coverage": coverage,
    "scenario_fit": scenario,
    "cost_model": cost,
    "throughput": throughput,
    "platform_facts": {r["id"]: {"value": r["value"], "unit": r["unit"], "adjustable": r["adjustable"], "source": r["source_url"]}
                       for r in read_csv("platform_facts.csv")},
    "offline_verification": json.loads(tests_path.read_text()) if tests_path.exists() else None,
}
(HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps({"coverage_all": coverage["counts_all"], "owasp": coverage["counts_owasp"], "mast": coverage["counts_mast"],
                  "mast_weighted": coverage["mast_prevalence_weighted_pct"],
                  "fit": {k: (v["bedrock"]["fit_pct"], v["oss"]["fit_pct"], v["winner"]) for k, v in fit.items()},
                  "sensitivity": scenario["sensitivity"], "per_req": cost["per_request_usd"],
                  "monthly": [(r["model"], r["requests_per_day"], r["total_usd_month"], r["guardrails_share_pct"]) for r in cost_rows],
                  "throughput": throughput}, indent=1))
