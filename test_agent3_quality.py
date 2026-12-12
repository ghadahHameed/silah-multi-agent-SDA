"""Regression tests for the review fixes of 2026-12-12.

1. Agent 1 retries a transient model failure (it used to stop after one try).
2. Agent 3 asked to send without an app password keeps the draft; it used
   to fall into simulation mode and report SENT for mail that never left.
3. Agent 3 writes from the product description and the company's own
   profile, not from two names; and the content check flags placeholders.

All offline: the model, SMTP and the rate limiter are faked.
"""

import smtplib

import pytest
from tenacity import wait_none

import orchestrator
import outreach_agent
import product_agent
from approval import evaluate_draft
from outreach_agent import ContactResearch

SENDER = {"name": "Ghadah", "company_name": "Silah AI", "email": "g@example.com", "phone": "+966500000000"}


@pytest.fixture(autouse=True)
def no_rate_limit(monkeypatch):
    monkeypatch.setattr(product_agent.LIMITER, "acquire", lambda: None)
    monkeypatch.setattr(outreach_agent.LIMITER, "acquire", lambda: None)


# --------------------------------------------------------------------------- #
# 1. Agent 1 retry
# --------------------------------------------------------------------------- #


class _FlakyModel:
    def __init__(self, failures: int, answer=None):
        self.failures = failures
        self.answer = answer
        self.calls = 0

    def invoke(self, _prompt):
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError("simulated 429")
        return self.answer


@pytest.fixture
def fast_retry(monkeypatch):
    monkeypatch.setattr(product_agent._invoke_model.retry, "wait", wait_none())


def test_agent1_retries_a_transient_failure_and_then_succeeds(monkeypatch, fast_retry):
    answer = product_agent.ProspectAnalysis(icp_industries=["Retail"], buyer_profile="A retailer.")
    model = _FlakyModel(failures=2, answer=answer)
    monkeypatch.setitem(product_agent._model_cache, "model", model)

    assert product_agent._invoke_model("prompt") is answer
    assert model.calls == 3


def test_agent1_gives_up_after_three_attempts_with_its_own_error(monkeypatch, fast_retry):
    model = _FlakyModel(failures=99)
    monkeypatch.setitem(product_agent._model_cache, "model", model)

    with pytest.raises(product_agent.ProductAnalysisError):
        product_agent._invoke_model("prompt")
    assert model.calls == 3


def test_agent1_does_not_retry_a_missing_key(monkeypatch, fast_retry):
    product_agent._model_cache.pop("model", None)
    monkeypatch.setenv("SILAH_OPENAI_API_KEY", "")
    calls = []
    real_get_model = product_agent._get_model
    monkeypatch.setattr(product_agent, "_get_model", lambda: calls.append(1) or real_get_model())

    with pytest.raises(RuntimeError, match="SILAH_OPENAI_API_KEY"):
        product_agent._invoke_model("prompt")
    assert len(calls) == 1


# --------------------------------------------------------------------------- #
# 2. No password -> never SENT
# --------------------------------------------------------------------------- #


class _ToolCallResponse:
    def __init__(self, subject="Hello", body="Dear team, ... Best regards, Ghadah"):
        self.tool_calls = [{"name": "send_email_tool",
                            "args": {"to_email": "x", "subject": subject, "body": body}}]


def _contact(**extra):
    return ContactResearch(company_id="C1", company_name="Reachable Co",
                           company_email="hi@example.com", research_status="found_in_dataset", **extra)


@pytest.mark.parametrize("password", ["", "DUMMY_PASSWORD", "  "])
def test_send_without_an_app_password_keeps_the_draft_and_never_reports_sent(monkeypatch, password):
    monkeypatch.setattr(outreach_agent, "_invoke_chain", lambda inputs: _ToolCallResponse())
    monkeypatch.setattr(smtplib, "SMTP", lambda *a, **k: pytest.fail("must not connect"))
    asked = []

    record = outreach_agent.run_outreach_agent(
        _contact(), "FrameFlow", "Ghadah", "Silah AI", "g@example.com", "+966", password,
        dry_run=False, approve=lambda *a: asked.append(a) or True,
    )

    assert record.outreach_status == "DRAFT"
    assert "no SMTP app password" in record.status_reason
    assert record.email_body  # the draft is kept for send_outreach.py
    assert asked == []  # no approval asked for a send that cannot happen


def test_send_with_a_real_password_still_goes_through_approval(monkeypatch):
    monkeypatch.setattr(outreach_agent, "_invoke_chain", lambda inputs: _ToolCallResponse())
    monkeypatch.setattr(outreach_agent, "send_actual_email", lambda *a: True)

    record = outreach_agent.run_outreach_agent(
        _contact(), "FrameFlow", "Ghadah", "Silah AI", "g@example.com", "+966", "abcdabcdabcdabcd",
        dry_run=False, approve=lambda *a: True,
    )
    assert record.outreach_status == "SENT"


# --------------------------------------------------------------------------- #
# 3. Agent 3 gets something to be specific about
# --------------------------------------------------------------------------- #


def test_agent3_prompt_carries_product_and_company_profile(monkeypatch):
    seen = {}
    monkeypatch.setattr(outreach_agent, "_invoke_chain", lambda inputs: seen.update(inputs) or _ToolCallResponse())

    outreach_agent.run_outreach_agent(
        _contact(industry="Retail", business_description="Electronics and appliance retailer.",
                 fit_reason="Large retail footprint."),
        "FrameFlow", "Ghadah", "Silah AI", "g@example.com", "+966",
        product_description="Reusable insulated bottles.",
    )

    assert seen["product_description"] == "Reusable insulated bottles."
    assert seen["industry"] == "Retail"
    assert seen["business_description"] == "Electronics and appliance retailer."
    assert seen["fit_reason"] == "Large retail footprint."
    assert seen["website"] == outreach_agent.NOT_PROVIDED  # missing -> said so, not blank


def test_agent3_prompt_fields_are_trimmed_and_capped():
    assert outreach_agent._prompt_field("  a \n b ") == "a b"
    assert outreach_agent._prompt_field(None) == outreach_agent.NOT_PROVIDED
    assert len(outreach_agent._prompt_field("x" * 10_000)) == outreach_agent.MAX_PROMPT_FIELD_CHARS


def test_the_prompt_template_uses_every_input_it_is_given():
    # Exact, not a subset: a stray {word} in the system prompt becomes a
    # variable nobody passes, and every live call fails with a KeyError.
    assert set(outreach_agent.prompt.input_variables) == {
        "product_name", "product_description", "company_name", "company_email", "industry",
        "website", "business_description", "fit_reason",
        "sender_name", "sender_company", "sender_email", "sender_phone",
    }


def test_adapter_maps_the_dataset_profile_and_agent2_reason():
    contact = orchestrator.adapt_agent2_company(
        {"company_id": "SA-038", "company_name": "eXtra", "reason": "Retail chain.",
         "email": "info@extra.example", "fit_score": 0.84, "match_level": "high match"},
        {"industry": "Retail", "business_description": "Consumer electronics retailer.", "website": "extra.example"},
    )
    assert contact.industry == "Retail"
    assert contact.business_description == "Consumer electronics retailer."
    assert contact.website == "extra.example"
    assert contact.fit_reason == "Retail chain."


def test_run_outreach_passes_product_description_and_profiles(monkeypatch):
    calls = []

    def fake(contact, *args, **kwargs):
        calls.append((contact, kwargs))
        return outreach_agent.OutreachResult(company_id=contact.company_id, company_name=contact.company_name,
                                             outreach_status="DRAFT", status_reason="ok")

    monkeypatch.setattr(orchestrator, "run_outreach_agent", fake)
    result = {
        "sender_info": SENDER,
        "product": {"name": "FrameFlow", "description": "Reusable bottles."},
        "companies": [{"company_id": "C1", "company_name": "One", "email": "a@x.com", "reason": "fits"}],
    }
    orchestrator.run_outreach(result, company_profiles={"C1": {"industry": "Retail"}})

    ((contact, kwargs),) = calls
    assert kwargs["product_description"] == "Reusable bottles."
    assert contact.industry == "Retail" and contact.fit_reason == "fits"


def test_load_company_profiles_reads_the_dataset_and_survives_a_bad_path(tmp_path):
    csv = tmp_path / "p.csv"
    csv.write_text(
        "company_id;company_name;industry;location;business_description;website;email;revenue_sar\n"
        "C1;One;Retail;Riyadh;Sells things.;one.example;a@one.example;1000\n",
        encoding="utf-8",
    )
    profiles = orchestrator.load_company_profiles(str(csv))
    assert profiles["C1"]["business_description"] == "Sells things."
    assert orchestrator.load_company_profiles(str(tmp_path / "missing.csv")) == {}


# --------------------------------------------------------------------------- #
# Content check: placeholders
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("body", [
    "Dear [Company] team, we help retailers grow. Best regards, Ghadah",
    "Dear team, {product} helps retailers. Best regards, Ghadah, Silah AI",
    "Dear <Recipient Name>, we help retailers grow. Best regards, Ghadah",
])
def test_content_check_flags_unfilled_placeholders(body):
    result = evaluate_draft(body, "", SENDER)
    assert not result["passed"]
    assert any("placeholder" in issue for issue in result["issues"])


def test_content_check_passes_a_clean_draft():
    body = ("Dear eXtra team,\n\nYour stores serve families across the Kingdom. "
            "Our bottles keep drinks cold for 24 hours.\n\nBest regards,\nGhadah\nSilah AI")
    assert evaluate_draft(body, "", SENDER) == {"passed": True, "issues": []}
