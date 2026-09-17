"""Live end-to-end run of the SILAH pipeline: Agent 1 -> Agent 2 -> Agent 3.

Not a test: the same end-to-end check as the 2026-09-16 integration report
(the cyber-training product, Riyadh, 5 companies), now going through
``orchestrator.run_pipeline``. Prints what that report asked for:

* Agent 1's industry list next to the industries Agent 2 actually used
  (its own Step 0 inference);
* the funnel and the shortlist composition (industry of each company);
* whether ``sender_info`` reached the final result intact;
* whether Agent 1's two-sentence buyer profile embeds sanely: the raw cosine
  spread over the scored companies, and a local side-by-side with Agent 2's
  own one-sentence profile (no extra API calls; the embedding model is local
  and Agent 2's profile is already in the Step 0 cache from this run).

It also runs the Agent 3 stage, which drafts one email per shortlisted
company. Drafts only: run_pipeline always calls Agent 3 with dry_run=True, so
nothing is sent and nothing is asked on stdin.

Costs about 27 API calls (Agent 1, Step 0, up to 20 Stage 2 calls, one Agent
3 draft per shortlisted company).
Run with:  ``python demo_pipeline_run.py``
"""

import json
import logging
import statistics
from collections import Counter

import scoring
from orchestrator import run_pipeline
from prospect_loader import load_prospects
from qualification_agent import DEFAULT_PROSPECTS_CSV
from scoring_config import MAX_DESCRIPTION_LENGTH

SAMPLE = dict(
    product_name="Cybersecurity Awareness Platform",
    product_description=(
        "A B2B platform that trains employees on cybersecurity awareness, "
        "phishing risks, and security best practices."
    ),
    sender_name="Aseel Alsaad",
    sender_company_name="Silah Demo Company",
    sender_email="aseel@example.com",
    sender_phone="+966500000000",
    preferred_city="Riyadh",
    requested_company_count=5,
)


def banner(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def _stats(values: list) -> str:
    if not values:
        return "n/a"
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    return (
        f"min {ordered[0]:.3f} | median {statistics.median(ordered):.3f} | "
        f"p95 {p95:.3f} | max {ordered[-1]:.3f}"
    )


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    banner("INPUT")
    print(json.dumps(SAMPLE, indent=2))

    result = run_pipeline(**SAMPLE)
    agent1 = result["agent1_output"]

    banner("AGENT 1 (product_agent.analyze_product)")
    print("status:", agent1["status"])
    print(f"icp_industries ({len(agent1['icp_industries'])}): {agent1['icp_industries']}")
    print(f"buyer_profile ({len(agent1['buyer_profile'].split('. '))} sentence(s)): {agent1['buyer_profile']!r}")

    if result["stopped_at"]:
        banner(f"PIPELINE STOPPED AT {result['stopped_at'].upper()}")
        print("status:", result["status"])
        print("clarification_question:", result["clarification_question"])
        print("sender_info intact:", result["sender_info"] == _expected_sender())
        return

    banner("AGENT 2 (qualification_agent.qualify_prospects) - what the industry gate actually used")
    print(
        f"icp_industries ({len(result['icp_industries'])}, source={result['industry_inference_source']}): "
        f"{result['icp_industries']}"
    )
    print(f"buyer_profile source: {result['buyer_profile_source']} (Agent 1's, passed through as-is)")
    print("funnel:", result["funnel_summary"])
    print("status:", result["status"], "| needs_human_review:", result["needs_human_review"])

    log = result["agent2_result"]["evaluation_log"]
    industry_by_id = {c["company_id"]: c["industry"] for c in load_prospects(DEFAULT_PROSPECTS_CSV)}
    scored = sorted((e for e in log if e["stage"] == "scored"), key=lambda e: e["fit_score"], reverse=True)

    banner(f"SHORTLIST - top {len(result['companies'])} handed to Agent 3")
    print("company_id present in every handoff entry:", all("company_id" in c for c in result["companies"]))
    for rank, company in enumerate(result["companies"], start=1):
        print(
            f"{rank}. {company['company_name']} ({company['company_id']})  "
            f"[{industry_by_id.get(company['company_id'], '?')}]  "
            f"fit {company['fit_score']:.2f} ({company['match_level']})  email: {company['email']}"
        )

    banner(f"ALL {len(scored)} LLM-SCORED COMPANIES, by fit_score (revenue is a score, not a gate)")
    print(f"{'#':>2}  {'company':30s} {'industry':24s} {'tier':7s} {'rev':>4} {'emb':>5} {'desc':>5} {'fit':>5}  sent")
    for rank, e in enumerate(scored, start=1):
        print(
            f"{rank:2d}  {e['company_name'][:30]:30s} {industry_by_id.get(e['company_id'], '?')[:24]:24s} "
            f"{e['revenue_tier']:7s} {e['revenue_score']:4.1f} {e['embedding_score']:5.2f} "
            f"{e['description_score']:5.2f} {e['fit_score']:5.2f}  {'yes' if e['selected'] else ''}"
        )
    print(f"by industry: {dict(Counter(industry_by_id.get(e['company_id'], '?') for e in scored))}")
    print(f"by revenue tier: {dict(Counter(e['revenue_tier'] for e in scored))}")

    banner("SENDER_INFO PASS-THROUGH")
    print("sender_info in final result:", json.dumps(result["sender_info"]))
    print("intact (equals the original input):", result["sender_info"] == _expected_sender())
    print("present in Agent 2's result dict:", "sender_info" in result["agent2_result"])

    banner("BUYER-PROFILE EMBEDDING SANITY (Stage 1, local model, no API calls)")
    raw = [e["embedding_similarity"] for e in scored if e["embedding_similarity"] is not None]
    normalized = [e["embedding_score"] for e in scored]
    print(f"scored set, Agent 1's 2-sentence profile: raw cosine {_stats(raw)}")
    print(
        f"  normalized embedding_score {_stats(normalized)}; "
        f"{sum(1 for s in normalized if s > 0)}/{len(normalized)} above the 0.20 noise floor"
    )

    cached = scoring._icp_inference_cache.get(SAMPLE["product_description"])
    if cached:
        _, agent2_profile = cached
        riyadh = [
            c for c in load_prospects(DEFAULT_PROSPECTS_CSV)
            if c["location"].casefold() == SAMPLE["preferred_city"].casefold() and c["business_description"].strip()
        ]
        shortlisted = {c["company_name"] for c in result["companies"]}
        print(f"\nside-by-side over the {len(riyadh)} {SAMPLE['preferred_city']} companies:")
        for label, profile in (
            ("Agent 1 profile (2 sentences)", result["buyer_profile"]),
            ("Agent 2 profile (1 sentence) ", agent2_profile),
        ):
            vector = scoring._embed_text(profile)
            sims = {
                c["company_name"]: scoring._cosine_similarity(
                    scoring._embed_text(c["business_description"][:MAX_DESCRIPTION_LENGTH]), vector
                )
                for c in riyadh
            }
            top3 = sorted(sims.items(), key=lambda item: item[1], reverse=True)[:3]
            print(f"  {label}: {_stats(list(sims.values()))}")
            print(f"    text: {profile!r}")
            print(f"    top-3 most similar: {[(name, round(sim, 3)) for name, sim in top3]}")
            print(
                f"    shortlisted companies: "
                f"{[(name, round(sim, 3)) for name, sim in sims.items() if name in shortlisted]}"
            )

    banner("AGENT 2 -> AGENT 3 HANDOFF (result['companies'])")
    print(json.dumps(result["companies"], indent=2, ensure_ascii=False))

    banner(f"AGENT 3 - {len(result['outreach'])} DRAFTS (nothing sent; dry run)")
    statuses = Counter(record["outreach_status"] for record in result["outreach"])
    print(f"statuses: {dict(statuses)}")
    print("nothing was sent:", all(r["outreach_status"] != "SENT" for r in result["outreach"]))
    for record in result["outreach"]:
        print(f"\n--- {record['company_name']} ({record['company_id']}) [{record['outreach_status']}] ---")
        print(f"    {record['status_reason']}")
        if record["email_subject"]:
            print(f"    Subject: {record['email_subject']}")
            body = record["email_body"] or ""
            for line in body.splitlines()[:6]:
                print(f"    | {line}")
            remaining = max(0, len(body.splitlines()) - 6)
            if remaining:
                print(f"    | ... {remaining} more lines")


def _expected_sender() -> dict:
    return {
        "name": SAMPLE["sender_name"],
        "company_name": SAMPLE["sender_company_name"],
        "email": SAMPLE["sender_email"],
        "phone": SAMPLE["sender_phone"],
    }


if __name__ == "__main__":
    main()
