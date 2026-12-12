"""SILAH orchestration layer: Agent 1 -> Agent 2 -> Agent 3.

The one place where each agent's output schema is translated into the next
agent's input. No agent imports another; all three stay usable on their own.

Four rules live here (README.md has the longer version):

1. Agent 2 infers its own target industries. ``adapt_agent1_output`` never
   forwards Agent 1's ``icp_industries``; Agent 2's Step 0
   (``scoring._resolve_icp`` -> ``_infer_icp_strict``) runs on the raw
   product description exactly as it does when Agent 2 runs alone. Agent 1's
   list is far broader for the same text (19 vs ~4 industries) and, pinned,
   it turned the industry gate into a pass-through: ~480/500 companies got
   through and the shortlist became the largest banks by revenue.
2. Clarification short-circuit. If Agent 1 returns ``needs_clarification``
   the pipeline stops there with Agent 1's question; ``qualify_prospects``
   is never called. Agent 2 runs only on ``status == "ready"``.
3. ``sender_info`` is an opaque pass-through as far as Agent 2 is concerned:
   copied from Agent 1's output onto the final result, never handed to Agent
   2. Agent 3 *does* use it, to sign the emails it writes.
4. Agent 3 drafts, it does not send. ``run_pipeline`` calls it with
   ``dry_run=True``, so a pipeline run produces reviewable drafts and never
   touches SMTP or stdin. Sending is a deliberate, separate act: call
   ``run_outreach_agent(..., dry_run=False)`` yourself.

Run directly:  ``python demo_pipeline_run.py``
"""

import logging
import os
from typing import Optional

from dotenv import load_dotenv

from outreach_agent import ContactResearch, OutreachResult, run_outreach_agent
from product_agent import Agent1Output, analyze_product
from prospect_loader import load_prospects
from qualification_agent import DEFAULT_LOG_PATH, DEFAULT_PROSPECTS_CSV, qualify_prospects
from scoring_config import OPENAI_MODEL as AGENT2_MODEL

load_dotenv()

logger = logging.getLogger("silah.orchestrator")

STATUS_READY = "ready"
STATUS_NEEDS_CLARIFICATION = "needs_clarification"

# How many of Agent 2's scored companies go to Agent 3: the same 1-5 band the
# Agent 2 demo enforces at its prompt. Agent 1 accepts any count >= 1, so the
# adapter clamps instead of rejecting.
TOP_N_MIN = 1
TOP_N_MAX = 5

AGENT1_STOP_REASON = (
    "Agent 1 could not identify target industries from the product description; "
    "Agent 2 was not called."
)


def _warn_if_models_differ() -> None:
    """Both agents should call the same model.

    Agent 1 reads ``OPENAI_MODEL`` from the shared .env; Agent 2 keeps its
    model in ``scoring_config``. Flag a drift once, at import.
    """
    configured = os.getenv("OPENAI_MODEL", "").strip()
    if configured and configured != AGENT2_MODEL:
        logger.warning(
            "OPENAI_MODEL=%r in the environment (Agent 1) but scoring_config.OPENAI_MODEL=%r "
            "(Agent 2): the two agents will call different models",
            configured,
            AGENT2_MODEL,
        )


_warn_if_models_differ()


def adapt_agent1_output(agent1_output: Agent1Output, original_product_text: str) -> dict:
    """Maps Agent 1's schema to Agent 2's qualify_prospects() parameters.

    Returns keyword arguments for ``qualify_prospects``. Run settings
    (``csv_path``, ``log_path``, ``verbose``) are not Agent 1's to decide,
    so the caller adds them.

    ``original_product_text`` is the product description the user typed:
    Agent 1's output does not carry it, and Agent 2 requires it (Step 0
    input, the Stage 2 prompt and its cache key).
    """
    prefs = agent1_output.search_preferences
    return {
        "icp_description": original_product_text,
        "target_location": prefs.preferred_city,
        "top_n": min(max(prefs.requested_company_count, TOP_N_MIN), TOP_N_MAX),
        # Passed through as-is. Agent 2 accepts a provided profile without
        # restyling it (Agent 1 writes two sentences; Agent 2's own is one).
        "buyer_profile": agent1_output.buyer_profile,
        # icp_industries: deliberately NOT taken from agent1_output. Leaving
        # it out makes qualify_prospects run its own Step 0 inference on
        # icp_description, the same as when Agent 2 is used alone (rule 1).
    }


def contact_email(company: dict) -> Optional[str]:
    """The company's real email address, or None when there isn't one.

    Agent 2 never leaves ``email`` blank: when a company has no address on
    file it puts a human-review sentence there instead ("needs human review
    - high fit but no contact info on file, search required"). Agent 3 must
    not try to mail that sentence, so anything that is not shaped like an
    address is reported as missing. Checking the shape rather than matching
    Agent 2's exact wording keeps this working if that note is reworded.
    """
    value = str(company.get("email") or "").strip()
    if not value or any(character.isspace() for character in value):
        return None
    local, separator, domain = value.partition("@")
    if not separator or not local or "." not in domain:
        return None
    return value


def adapt_agent2_company(company: dict, profile: Optional[dict] = None) -> ContactResearch:
    """Maps one entry of Agent 2's ``companies`` list to Agent 3's input.

    Agent 2's handoff carries ``company_id``, ``company_name`` and ``email``;
    Agent 3's ``ContactResearch`` wants the first two plus ``company_email``
    and a ``research_status``. Agent 2's ``reason`` (why the company could
    buy) goes across as ``fit_reason``; ``fit_score`` and ``match_level``
    stay behind, so the email never talks about scores.

    ``profile`` is the company's dataset row (``industry``,
    ``business_description``, ``website``). Agent 2's handoff does not carry
    them, and without them Agent 3 had only a company name to write from.
    """
    email = contact_email(company)
    profile = profile or {}

    def _text(value) -> Optional[str]:
        value = str(value or "").strip()
        return value or None

    return ContactResearch(
        company_id=str(company.get("company_id") or "unknown"),
        company_name=str(company.get("company_name") or ""),
        company_email=email,
        # Agent 2 looked the address up in the dataset; nobody researched a
        # missing one yet, which is exactly what Agent 3 flags for review.
        research_status="found_in_dataset" if email else "no_contact_on_file",
        industry=_text(profile.get("industry")),
        business_description=_text(profile.get("business_description")),
        website=_text(profile.get("website")),
        fit_reason=_text(company.get("reason")),
    )


def load_company_profiles(csv_path: str) -> dict:
    """``company_id`` -> dataset row, for the details Agent 2 does not hand on.

    Best effort: a dataset that cannot be read again costs the emails some
    specificity, not the run, so this returns {} instead of raising.
    """
    try:
        return {str(row.get("company_id")): row for row in load_prospects(csv_path)}
    except Exception as error:
        logger.warning("could not load company profiles from %s (%s); Agent 3 writes from names only",
                       csv_path, error.__class__.__name__)
        return {}


def run_outreach(
    result: dict,
    *,
    dry_run: bool = True,
    approve=None,
    app_password: str = "",
    company_profiles: Optional[dict] = None,
) -> list:
    """Run Agent 3 over the companies in a finished pipeline result.

    Returns one ``OutreachResult`` dict per company, in the same order.
    ``dry_run`` defaults to True: emails are drafted for review, nothing is
    sent and nothing is asked on stdin (rule 4). The sender block comes from
    Agent 1's ``sender_info``, which is what it was carried through for.

    ``company_profiles`` (``company_id`` -> dataset row, see
    ``load_company_profiles``) gives Agent 3 each company's industry and
    description. Without it the emails are written from names alone.
    """
    try:
        sender = result["sender_info"]
        product_name = result["product"]["name"]
        companies = result["companies"]
        product_description = (result["product"] or {}).get("description") or ""
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(
            "run_outreach expects a result from run_pipeline (needs sender_info, "
            f"product.name and companies); got {error}"
        ) from error

    outreach: list = []
    for company in companies:
        profile = (company_profiles or {}).get(str(company.get("company_id")))
        contact = adapt_agent2_company(company, profile)
        try:
            record = run_outreach_agent(
                contact,
                product_name,
                sender["name"],
                sender["company_name"],
                sender["email"],
                sender["phone"],
                app_password,
                dry_run=dry_run,
                approve=approve,
                product_description=product_description,
            )
        except Exception as error:
            # Agent 3 already degrades a failed draft to REVIEW on its own; this
            # catches anything it could not, so one company never costs the rest.
            logger.warning(
                "Agent 3 failed for %s (%s); recording it for review",
                contact.company_name, error.__class__.__name__,
            )
            record = OutreachResult(
                company_id=contact.company_id,
                company_name=contact.company_name,
                outreach_status="REVIEW",
                status_reason=f"Outreach failed ({error.__class__.__name__}). Needs human review.",
            )
        outreach.append(record.model_dump())
    logger.info(
        "Agent 3: %d companies -> %s",
        len(outreach),
        {status: sum(1 for r in outreach if r["outreach_status"] == status) for status in
         {r["outreach_status"] for r in outreach}} or "nothing to draft",
    )
    return outreach


def _final_result(
    agent1_output: Agent1Output,
    product: dict,
    *,
    status: str,
    stopped_at: Optional[str],
    clarification_question: Optional[str],
    reason: Optional[str],
    agent2_result: Optional[dict],
) -> dict:
    """The Agent 3 handoff. Same keys whether the run completed or stopped early."""
    agent2 = agent2_result or {}
    return {
        "status": status,
        # None when Agent 2 ran to completion; "agent1" / "agent2" when the
        # pipeline stopped at that agent's clarification request.
        "stopped_at": stopped_at,
        "clarification_question": clarification_question,
        "reason": reason,
        "product": dict(product),
        # Rule 3: Agent 1's sender_info, verbatim. Agent 2 never saw it.
        "sender_info": agent1_output.sender_info.model_dump(),
        "search_preferences": agent1_output.search_preferences.model_dump(),
        # Rule 1: these are Agent 2's own (Step 0), not Agent 1's list. Agent
        # 1's answer is still on the record under ``agent1_output``.
        "icp_industries": list(agent2.get("icp_industries") or []),
        "industry_inference_source": agent2.get("industry_inference_source", "not_run"),
        "buyer_profile": agent2.get("buyer_profile"),
        "buyer_profile_source": agent2.get("buyer_profile_source", "not_run"),
        "funnel_summary": agent2.get("funnel_summary"),
        # The Agent 3 contract list (company_id, company_name, fit_score, match_level, reason, email).
        "companies": list(agent2.get("companies") or []),
        "selected": agent2.get("selected"),
        "needs_human_review": agent2.get("needs_human_review", True),
        "review_reason": agent2.get("review_reason", reason),
        # Agent 3's drafts, one per company in the same order, or [] when the
        # outreach stage did not run (pipeline stopped early, or outreach=False).
        "outreach": [],
        "agent1_output": agent1_output.model_dump(),
        "agent2_result": agent2_result,
    }


def assemble_result(agent1_output: Agent1Output, agent2_result: dict, product: dict) -> dict:
    """Combine Agent 2's result with what only Agent 1 knows (sender, preferences)."""
    status = agent2_result["status"]
    stopped_at = "agent2" if status == STATUS_NEEDS_CLARIFICATION else None
    return _final_result(
        agent1_output,
        product,
        status=status,
        stopped_at=stopped_at,
        clarification_question=agent2_result.get("prompt_for_user") if stopped_at else None,
        reason=agent2_result.get("reason"),
        agent2_result=agent2_result,
    )


def run_pipeline(
    product_name: str,
    product_description: str,
    sender_name: str,
    sender_company_name: str,
    sender_email: str,
    sender_phone: str,
    preferred_city: Optional[str] = None,
    requested_company_count: Optional[int] = None,
    *,
    csv_path: str = DEFAULT_PROSPECTS_CSV,
    log_path: str = DEFAULT_LOG_PATH,
    verbose: bool = False,
    outreach: bool = True,
) -> dict:
    """Run all three agents in order and return the combined result.

    Agent 1 profiles the product; Agent 2 qualifies and ranks companies (only
    if Agent 1 is ready, rule 2); Agent 3 drafts one outreach email per
    shortlisted company. Takes exactly Agent 1's inputs. ``csv_path`` /
    ``log_path`` / ``verbose`` are Agent 2 run settings.

    ``outreach`` runs the Agent 3 stage; set it False to stop after Agent 2.
    Agent 3 is always called in dry-run mode here: it drafts for review and
    never sends (rule 4). ``run_outreach(result, dry_run=False)`` is the
    deliberate second step that actually sends.
    """
    agent1_output = analyze_product(
        product_name=product_name,
        product_description=product_description,
        sender_name=sender_name,
        sender_company_name=sender_company_name,
        sender_email=sender_email,
        sender_phone=sender_phone,
        preferred_city=preferred_city,
        requested_company_count=requested_company_count,
    )
    product = {"name": product_name, "description": product_description}

    if agent1_output.status == STATUS_NEEDS_CLARIFICATION:
        # Rule 2: hand Agent 1's question back. Calling Agent 2 here would let
        # it treat the empty industry list as "not provided" and guess anyway,
        # hiding that Agent 1 had already flagged the description as too vague.
        logger.info("Agent 1 needs clarification; Agent 2 not called")
        return _final_result(
            agent1_output,
            product,
            status=STATUS_NEEDS_CLARIFICATION,
            stopped_at="agent1",
            clarification_question=agent1_output.clarification_question,
            reason=AGENT1_STOP_REASON,
            agent2_result=None,
        )
    if agent1_output.status != STATUS_READY:
        raise ValueError(
            f"Agent 1 returned unknown status {agent1_output.status!r}; "
            f"expected {STATUS_READY!r} or {STATUS_NEEDS_CLARIFICATION!r}"
        )

    agent2_kwargs = adapt_agent1_output(agent1_output, product_description)
    logger.info(
        "Agent 1 ready (%d industries, not forwarded); calling Agent 2 with %s",
        len(agent1_output.icp_industries),
        {key: value for key, value in agent2_kwargs.items() if key != "buyer_profile"},
    )
    agent2_result = qualify_prospects(**agent2_kwargs, csv_path=csv_path, log_path=log_path, verbose=verbose)
    result = assemble_result(agent1_output, agent2_result, product)

    if outreach and result["companies"]:
        # Drafts only. Nothing here can send an email or block on stdin.
        result["outreach"] = run_outreach(
            result, dry_run=True, company_profiles=load_company_profiles(csv_path)
        )
    elif outreach:
        logger.info("Agent 3 skipped: Agent 2 returned no companies (%s)", result["status"])
    return result
