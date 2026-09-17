"""Offline tests for the orchestration layer: no API key, no network.

Agent 1 and Agent 2 are swapped out at their orchestrator entry points
(``orchestrator.analyze_product`` / ``orchestrator.qualify_prospects``),
except in the industry-gate test, which runs the real ``qualify_prospects``
with only Agent 2's external calls (embedding, both LLM calls) faked, the
same way ``test_agent2_scoring.py`` does.

Run:  pytest test_orchestrator.py -q
"""

import csv
import inspect

import pytest

import orchestrator
import scoring
from orchestrator import TOP_N_MAX, TOP_N_MIN, adapt_agent1_output, run_pipeline
from product_agent import Agent1Output, SearchPreferences, SenderInfo
from qualification_agent import qualify_prospects

PRODUCT_NAME = "Cybersecurity Awareness Platform"
PRODUCT_TEXT = (
    "A B2B platform that trains employees on cybersecurity awareness, "
    "phishing risks, and security best practices."
)
SENDER = {
    "name": "Aseel Alsaad",
    "company_name": "Silah Demo Company",
    "email": "aseel@example.com",
    "phone": "+966500000000",
}
# Agent 1's answer for PRODUCT_TEXT in the 2026-09-16 integration run: 19 of
# the 47 categories. Agent 2's own Step 0 gives ~4 for the same text.
AGENT1_INDUSTRIES = [
    "Cybersecurity", "Information Technology", "Software", "Banking", "Financial Services",
    "Fintech", "Insurance", "Healthcare", "Pharmaceuticals", "Telecommunications",
    "Cloud Communications", "Manufacturing", "Energy", "Utilities", "Education", "Retail",
    "E-commerce Technology", "Logistics", "Airlines",
]
# Two sentences, buyer-characteristics register (Agent 2's own profile is one
# sentence in company-description register). Passed through as-is.
AGENT1_PROFILE = (
    "Mid-sized to large organizations with distributed workforces, sensitive data, regulatory "
    "obligations, or significant exposure to phishing and social-engineering attacks. Likely buyers "
    "include companies with dedicated IT, cybersecurity, risk, compliance, or HR teams that need "
    "scalable employee training."
)
PIPELINE_INPUT = dict(
    product_name=PRODUCT_NAME,
    product_description=PRODUCT_TEXT,
    sender_name=SENDER["name"],
    sender_company_name=SENDER["company_name"],
    sender_email=SENDER["email"],
    sender_phone=SENDER["phone"],
    preferred_city="Riyadh",
    requested_company_count=5,
)


def make_agent1_output(status="ready", industries=None, city="Riyadh", count=5, question=None):
    ready = status == "ready"
    return Agent1Output(
        status=status,
        icp_industries=list(AGENT1_INDUSTRIES if industries is None else industries) if ready else [],
        buyer_profile=AGENT1_PROFILE if ready else "",
        sender_info=SenderInfo(**SENDER),
        search_preferences=SearchPreferences(preferred_city=city, requested_company_count=count),
        clarification_question=None if ready else (question or "What business problem does this product solve?"),
    )


def make_agent2_result(status="ok", **overrides):
    """The dict qualify_prospects returns, with every key it documents."""
    result = {
        "status": status,
        "reason": None,
        "prompt_for_user": None,
        "funnel_summary": "4 loaded -> 3 in Riyadh -> 1 with industry match -> 1 scored",
        "companies": [
            {
                "company_id": "C1",
                "company_name": "CyberShield Riyadh",
                "fit_score": 0.8,
                "match_level": "high match",
                "reason": "fake",
                "email": "hello@cybershield.example",
            }
        ],
        "evaluation_log": [],
        "icp_industries": ["Cybersecurity"],
        "industry_inference_source": "llm",
        "buyer_profile": AGENT1_PROFILE,
        "buyer_profile_source": "provided",
        "selected": {"company_id": "C1", "fit_score": 0.8},
        "needs_human_review": False,
        "review_reason": None,
    }
    result.update(overrides)
    return result


class FakeAgents:
    """Stand-ins for both agents that record every call the orchestrator makes."""

    def __init__(self):
        self.agent1_output = make_agent1_output()
        self.agent1_calls = []
        self.agent2_result = make_agent2_result()
        self.agent2_calls = []

    def analyze_product(self, **kwargs):
        self.agent1_calls.append(kwargs)
        return self.agent1_output

    def qualify_prospects(self, **kwargs):
        self.agent2_calls.append(kwargs)
        return self.agent2_result


@pytest.fixture
def fake_agents(monkeypatch):
    fakes = FakeAgents()
    monkeypatch.setattr(orchestrator, "analyze_product", fakes.analyze_product)
    monkeypatch.setattr(orchestrator, "qualify_prospects", fakes.qualify_prospects)
    return fakes


# --------------------------------------------------------------------------- #
# 1. adapt_agent1_output - the field mapping
# --------------------------------------------------------------------------- #


def test_adapt_maps_every_field_agent2_needs():
    out = adapt_agent1_output(make_agent1_output(city="Jeddah", count=3), PRODUCT_TEXT)
    assert out == {
        "icp_description": PRODUCT_TEXT,
        "target_location": "Jeddah",
        "top_n": 3,
        "buyer_profile": AGENT1_PROFILE,
    }


def test_adapt_does_not_forward_agent1_industries():
    agent1 = make_agent1_output()
    assert len(agent1.icp_industries) == 19  # the broad list exists on Agent 1's side...
    out = adapt_agent1_output(agent1, PRODUCT_TEXT)
    assert "icp_industries" not in out  # ...and never reaches Agent 2's gate
    for field in ("status", "sender_info", "clarification_question", "search_preferences"):
        assert field not in out


def test_adapt_takes_product_text_from_the_input_not_from_agent1():
    # Agent1Output carries no product text at all; the raw input is threaded through.
    assert not any("product" in name or "description" in name for name in Agent1Output.model_fields)
    out = adapt_agent1_output(make_agent1_output(), "some other text")
    assert out["icp_description"] == "some other text"


def test_adapt_output_binds_to_qualify_prospects_signature():
    out = adapt_agent1_output(make_agent1_output(), PRODUCT_TEXT)
    bound = inspect.signature(qualify_prospects).bind(**out)  # TypeError on any rename, either side
    bound.apply_defaults()
    assert bound.arguments["icp_industries"] is None  # Agent 2's default: infer its own


@pytest.mark.parametrize("requested, expected", [(1, 1), (3, 3), (5, 5), (6, 5), (10, 5), (250, 5)])
def test_adapt_clamps_top_n_to_agent2_band(requested, expected):
    out = adapt_agent1_output(make_agent1_output(count=requested), PRODUCT_TEXT)
    assert out["top_n"] == expected
    assert TOP_N_MIN <= out["top_n"] <= TOP_N_MAX


def test_adapt_passes_a_missing_city_through_as_none():
    out = adapt_agent1_output(make_agent1_output(city=None), PRODUCT_TEXT)
    assert out["target_location"] is None  # Agent 2 then scores every city, as documented


# --------------------------------------------------------------------------- #
# 2. sender_info - opaque pass-through
# --------------------------------------------------------------------------- #


def test_sender_info_survives_the_full_path_untouched(fake_agents):
    result = run_pipeline(**PIPELINE_INPUT)
    assert result["sender_info"] == SENDER
    assert result["sender_info"] == fake_agents.agent1_output.sender_info.model_dump()
    # Agent 2 never received it: no parameter for it, and it is not forced into one.
    (agent2_kwargs,) = fake_agents.agent2_calls
    assert "sender_info" not in agent2_kwargs
    assert not any("sender" in key for key in agent2_kwargs)


def test_sender_info_is_present_when_the_pipeline_stops_early(fake_agents):
    fake_agents.agent1_output = make_agent1_output(status="needs_clarification")
    assert run_pipeline(**PIPELINE_INPUT)["sender_info"] == SENDER

    fake_agents.agent1_output = make_agent1_output()
    fake_agents.agent2_result = make_agent2_result(
        status="needs_clarification", prompt_for_user="Who buys it?", companies=[]
    )
    assert run_pipeline(**PIPELINE_INPUT)["sender_info"] == SENDER


# --------------------------------------------------------------------------- #
# 3. Clarification short-circuit and sequencing
# --------------------------------------------------------------------------- #


def test_agent1_clarification_stops_before_agent2(fake_agents):
    fake_agents.agent1_output = make_agent1_output(status="needs_clarification", question="What does it do?")
    result = run_pipeline(**PIPELINE_INPUT)
    assert fake_agents.agent2_calls == []  # Agent 2's entry point was never invoked
    assert result["status"] == "needs_clarification"
    assert result["stopped_at"] == "agent1"
    assert result["clarification_question"] == "What does it do?"
    assert result["companies"] == []
    assert result["icp_industries"] == []
    assert result["agent2_result"] is None
    assert result["needs_human_review"] is True


def test_agent2_runs_once_when_agent1_is_ready(fake_agents):
    result = run_pipeline(**PIPELINE_INPUT)
    assert len(fake_agents.agent1_calls) == 1
    assert len(fake_agents.agent2_calls) == 1
    (kwargs,) = fake_agents.agent2_calls
    assert kwargs["icp_description"] == PRODUCT_TEXT
    assert kwargs["target_location"] == "Riyadh"
    assert kwargs["top_n"] == 5
    assert kwargs["buyer_profile"] == AGENT1_PROFILE
    assert "icp_industries" not in kwargs
    assert result["status"] == "ok"
    assert result["stopped_at"] is None
    assert result["clarification_question"] is None
    assert result["product"] == {"name": PRODUCT_NAME, "description": PRODUCT_TEXT}
    assert result["companies"] == fake_agents.agent2_result["companies"]
    assert result["icp_industries"] == ["Cybersecurity"]  # Agent 2's, not Agent 1's 19
    assert result["agent1_output"]["icp_industries"] == AGENT1_INDUSTRIES  # still on the record
    assert result["agent2_result"] is fake_agents.agent2_result


def test_agent1_receives_exactly_the_pipeline_input(fake_agents):
    run_pipeline(**PIPELINE_INPUT)
    assert fake_agents.agent1_calls == [PIPELINE_INPUT]


def test_agent2_clarification_is_surfaced_the_same_way(fake_agents):
    fake_agents.agent2_result = make_agent2_result(
        status="needs_clarification",
        prompt_for_user="Who is the typical buyer?",
        companies=[],
        icp_industries=[],
        industry_inference_source="llm_empty",
    )
    result = run_pipeline(**PIPELINE_INPUT)
    assert result["status"] == "needs_clarification"
    assert result["stopped_at"] == "agent2"
    assert result["clarification_question"] == "Who is the typical buyer?"
    assert result["companies"] == []


def test_unknown_agent1_status_is_an_error_not_a_silent_run(fake_agents):
    fake_agents.agent1_output = make_agent1_output().model_copy(update={"status": "pending"})
    with pytest.raises(ValueError, match="pending"):
        run_pipeline(**PIPELINE_INPUT)
    assert fake_agents.agent2_calls == []


# --------------------------------------------------------------------------- #
# 4. The industry gate is driven by Agent 2's own inference (real Agent 2,
#    external calls faked)
# --------------------------------------------------------------------------- #

_VOCAB = ["bank", "cyber", "phishing", "training", "dates", "farm"]


def _fake_embed(text: str):
    lowered = (text or "").lower()
    return [1.0 if word in lowered else 0.0 for word in _VOCAB]


@pytest.fixture
def offline_agent2(monkeypatch):
    """Real qualify_prospects; only Agent 2's external calls are faked."""
    monkeypatch.setattr(scoring, "_embed_text", _fake_embed)
    monkeypatch.setattr(scoring, "_embed_texts", lambda texts: None)
    monkeypatch.setattr(
        scoring, "_call_llm", lambda product, business: {"description_score": 0.8, "reasoning": "fake"}
    )
    monkeypatch.setattr(scoring, "_llm_cache", {})
    infer_calls = []

    def _fake_infer(product, known):
        infer_calls.append(product)
        return {
            "industries": ["Cybersecurity"],
            "buyer_profile": "A cybersecurity consultancy running phishing training.",
        }

    monkeypatch.setattr(scoring, "_call_llm_infer", _fake_infer)
    monkeypatch.setattr(scoring, "_icp_inference_cache", {})
    return infer_calls


COMPANIES = [
    dict(
        company_id="C1", company_name="CyberShield Riyadh", industry="Cybersecurity", location="Riyadh",
        business_description="Cyber security consulting and phishing training for enterprises.",
        website="", email="hello@cybershield.example", revenue_sar="500000000",
    ),
    # Banking is on Agent 1's list. Pinned, this top-revenue bank passes the
    # gate and tops the shortlist; against Agent 2's own ["Cybersecurity"] it
    # scores 0.0 (not adjacent, not two hops away) and is cut.
    dict(
        company_id="C2", company_name="Giant Bank", industry="Banking", location="Riyadh",
        business_description="Retail and corporate bank.",
        website="", email="info@giantbank.example", revenue_sar="90000000000",
    ),
    dict(
        company_id="C3", company_name="Date Farm Co", industry="Agriculture Investment", location="Riyadh",
        business_description="Grows and exports dates from its farm.",
        website="", email="", revenue_sar="2000000000",
    ),
    dict(
        company_id="C4", company_name="CyberShield Jeddah", industry="Cybersecurity", location="Jeddah",
        business_description="Cyber security training.",
        website="", email="", revenue_sar="500000000",
    ),
]


@pytest.fixture
def prospects_csv(tmp_path):
    path = tmp_path / "prospects.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COMPANIES[0]))
        writer.writeheader()
        writer.writerows(COMPANIES)
    return str(path)


def test_industry_gate_uses_agent2_inference_not_agent1_list(monkeypatch, offline_agent2, prospects_csv, tmp_path):
    monkeypatch.setattr(orchestrator, "analyze_product", lambda **kwargs: make_agent1_output())
    result = run_pipeline(**PIPELINE_INPUT, csv_path=prospects_csv, log_path=str(tmp_path / "log.jsonl"))

    assert offline_agent2 == [PRODUCT_TEXT]  # Step 0 ran once, on the raw product text
    assert result["icp_industries"] == ["Cybersecurity"]  # Agent 2's answer, not Agent 1's 19
    assert result["industry_inference_source"] == "llm"
    assert result["buyer_profile"] == AGENT1_PROFILE  # Agent 1's profile was still used as-is
    assert result["buyer_profile_source"] == "provided"

    assert result["status"] == "ok"
    assert [company["company_name"] for company in result["companies"]] == ["CyberShield Riyadh"]
    assert result["companies"][0]["company_id"] == "C1"  # Agent 3's contact research keys on it
    by_id = {entry["company_id"]: entry for entry in result["agent2_result"]["evaluation_log"]}
    assert by_id["C2"]["stage"] == "pre-filtered" and by_id["C2"]["pre_filter_cut"] == "industry"
    assert by_id["C3"]["stage"] == "pre-filtered" and by_id["C3"]["pre_filter_cut"] == "industry"
    assert by_id["C4"]["stage"] == "location-filtered"
    assert result["sender_info"] == SENDER
