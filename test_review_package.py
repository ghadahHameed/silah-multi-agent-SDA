"""Tests for the consolidated review package.

Offline like the rest of the suite: the one model call this layer can make
(the ``selection_reason`` rewrite) is faked, so both the LLM path and the
template path are exercised without a key.

Run with:  pytest test_review_package.py
"""

import pytest

import review_package
from review_package import (
    NO_CONTACT_TEXT,
    build_review_package,
    format_selection_reason,
    missing_contact_notice,
    render_markdown,
    render_review_package,
    template_selection_reason,
    write_review_package,
)

REQUIRED_FIELDS = (
    "company_name",
    "company_id",
    "match_level",
    "fit_score",
    "contact_email",
    "selection_reason",
    "draft_email",
)

# The register Agent 2's reason field actually comes back in: terse, and
# starting mid-thought. This is the string the formatting step has to change.
RAW_REASON = "The company appears to provide IT services to enterprise clients"


def company(index: int, *, fit: float, level: str = "high match", email: str = "") -> dict:
    return {
        "company_id": f"SA-{index:03d}",
        "company_name": f"Test Company {index}",
        "fit_score": fit,
        "match_level": level,
        "reason": RAW_REASON,
        "email": email or f"info{index}@example.com",
    }


def draft(index: int, *, body: str = "Hello team,\n\nRegards,\nAisha") -> dict:
    return {
        "company_id": f"SA-{index:03d}",
        "company_name": f"Test Company {index}",
        "outreach_status": "DRAFT",
        "status_reason": "Drafted for review (dry run); nothing was sent.",
        "email_subject": f"A proposal for Test Company {index}",
        "email_body": body,
    }


def result_with(top_n: int) -> dict:
    """A finished pipeline result with ``top_n`` fully drafted companies."""
    scores = [0.80, 0.72, 0.65, 0.51, 0.42]
    companies = [company(i + 1, fit=scores[i]) for i in range(top_n)]
    return {"companies": companies, "outreach": [draft(i + 1) for i in range(top_n)]}


@pytest.fixture(autouse=True)
def template_style(monkeypatch):
    """Default every test to the offline path; the LLM tests opt back in."""
    monkeypatch.setenv(review_package.REASON_STYLE_ENV_VAR, review_package.STYLE_TEMPLATE)


# --------------------------------------------------------------------------- #
# Completeness: every shortlisted company, every field
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("top_n", [1, 2, 3, 4, 5])
def test_package_covers_every_shortlisted_company(top_n):
    """1-5 companies in, the same 1-5 out, each with every field populated."""
    records = build_review_package(result_with(top_n))

    assert len(records) == top_n
    assert [r["company_id"] for r in records] == [f"SA-{i + 1:03d}" for i in range(top_n)]
    for record in records:
        for field in REQUIRED_FIELDS:
            assert field in record, f"{field} missing from the record"
        assert record["company_name"]
        assert record["match_level"]
        assert isinstance(record["fit_score"], float)
        assert record["contact_email"]
        assert record["selection_reason"]
        # Drafted companies carry a real subject and body, not a placeholder.
        assert record["draft_email"]["subject"]
        assert record["draft_email"]["body"]


def test_records_are_ordered_by_fit_score_descending():
    unsorted = {
        "companies": [company(1, fit=0.42), company(2, fit=0.80), company(3, fit=0.65)],
        "outreach": [draft(1), draft(2), draft(3)],
    }
    scores = [record["fit_score"] for record in build_review_package(unsorted)]
    assert scores == sorted(scores, reverse=True)


def test_missing_contact_gets_a_placeholder_not_an_empty_field():
    """A company with no address still carries every field, plainly explained."""
    no_contact = {
        "companies": [
            company(1, fit=0.82, email="needs human review — high fit but no contact info on file"),
        ],
        # Agent 3 writes no draft when there is nothing to write to.
        "outreach": [{
            "company_id": "SA-001",
            "company_name": "Test Company 1",
            "outreach_status": "REVIEW",
            "status_reason": "Missing company email. Needs human review.",
        }],
    }
    record = build_review_package(no_contact)[0]

    for field in REQUIRED_FIELDS:
        assert field in record
    assert record["contact_email"] == NO_CONTACT_TEXT
    assert record["draft_email"] is None
    # The two facts stay separate: strong lead, missing detail.
    assert "high-fit prospect (0.82)" in record["draft_note"]
    assert "No contact information" in record["draft_note"]
    assert "manual follow-up" in record["draft_note"]


@pytest.mark.parametrize(
    "level, phrase",
    [("high match", "high-fit"), ("medium match", "moderate-fit"), ("low match", "low-fit")],
)
def test_missing_contact_notice_scales_with_match_level(level, phrase):
    notice = missing_contact_notice(level, 0.55)
    assert f"{phrase} prospect (0.55)" in notice


def test_a_failed_draft_is_not_reported_as_a_missing_contact():
    """A company that has an address but no draft has a different problem."""
    failed = {
        "companies": [company(1, fit=0.77, email="info@example.com")],
        "outreach": [{
            "company_id": "SA-001",
            "company_name": "Test Company 1",
            "outreach_status": "REVIEW",
            "status_reason": "Draft failed (APITimeoutError). Needs human review.",
        }],
    }
    record = build_review_package(failed)[0]
    assert record["contact_email"] == "info@example.com"
    assert record["draft_email"] is None
    assert "No contact information" not in record["draft_note"]
    assert "APITimeoutError" in record["draft_note"]


# --------------------------------------------------------------------------- #
# selection_reason: always written, never the raw string
# --------------------------------------------------------------------------- #


def test_template_reason_is_not_the_raw_reason():
    """The template path visibly reformats what Agent 2 handed over."""
    formatted = template_selection_reason("Test Company 1", "high match", 0.8, RAW_REASON)

    assert formatted
    assert formatted.strip() != RAW_REASON
    assert formatted != RAW_REASON.strip()
    assert RAW_REASON not in (formatted[: len(RAW_REASON)],)  # not merely prefixed
    assert formatted.startswith("Test Company 1 was selected with a high match (0.80)")
    assert formatted.endswith(".")


def test_llm_reason_is_used_when_the_call_succeeds(monkeypatch):
    rewritten = (
        "Test Company 1 was shortlisted as a high match because it provides information "
        "technology services to enterprise clients."
    )
    monkeypatch.setattr(review_package, "_llm_selection_reason", lambda *args, **kwargs: rewritten)

    assert format_selection_reason("Test Company 1", "high match", 0.8, RAW_REASON, style="llm") == rewritten


def test_llm_reason_falls_back_to_the_template_when_the_call_fails(monkeypatch):
    """A failed rewrite costs polish, never the package."""
    monkeypatch.setattr(review_package, "_llm_selection_reason", lambda *args, **kwargs: None)

    formatted = format_selection_reason("Test Company 1", "high match", 0.8, RAW_REASON, style="llm")
    assert formatted == template_selection_reason("Test Company 1", "high match", 0.8, RAW_REASON)


def test_an_llm_echo_of_the_input_is_rejected(monkeypatch):
    """A "rewrite" identical to its input did not do the job it was called for."""
    monkeypatch.setattr(review_package, "_llm_selection_reason", lambda *args, **kwargs: RAW_REASON)

    formatted = format_selection_reason("Test Company 1", "high match", 0.8, RAW_REASON, style="llm")
    assert formatted != RAW_REASON
    assert formatted.startswith("Test Company 1 was selected")


def test_llm_call_failure_is_swallowed(monkeypatch):
    """The real rewrite function returns None rather than raising."""
    def boom():
        raise RuntimeError("SILAH_OPENAI_API_KEY is not set")

    monkeypatch.setattr(review_package, "_get_openai_client", boom)
    assert review_package._llm_selection_reason("Test Company 1", "high match", 0.8, RAW_REASON) is None


@pytest.mark.parametrize("style", ["template", "llm"])
def test_selection_reason_is_never_empty_and_never_verbatim(style, monkeypatch):
    """Whichever path runs, every shortlisted company gets rewritten prose."""
    if style == "llm":
        monkeypatch.setattr(
            review_package,
            "_llm_selection_reason",
            lambda name, level, score, reason: f"{name} was assessed as a {level} prospect.",
        )

    for record in build_review_package(result_with(5), style=style):
        assert record["selection_reason"].strip()
        assert record["selection_reason"].strip() != RAW_REASON
        assert record["selection_reason"].strip() != RAW_REASON + "."


def test_selection_reason_survives_a_company_with_no_recorded_reason():
    blank = {"companies": [dict(company(1, fit=0.8), reason="")], "outreach": [draft(1)]}
    reason = build_review_package(blank)[0]["selection_reason"]

    assert reason.strip()
    assert reason.endswith(".")
    assert "no detailed assessment was recorded" in reason


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def test_rendered_block_holds_the_whole_shortlist():
    rendered = render_review_package(build_review_package(result_with(3)))

    assert "FINAL REVIEW PACKAGE — 3 companies" in rendered
    for index in (1, 2, 3):
        assert f"[{index}] Test Company {index} — High Match" in rendered
        assert f"info{index}@example.com" in rendered
        assert f"A proposal for Test Company {index}" in rendered
    assert rendered.count("--- Draft Email ---") == 3
    assert "Why this company:" in rendered


def test_rendered_block_does_not_rewrap_the_email_body():
    """The reviewer approves the exact paragraphs that will be sent."""
    body = "Dear team,\n\nA sentence that is quite long but must stay on one single line.\n\nAisha"
    one = {"companies": [company(1, fit=0.8)], "outreach": [draft(1, body=body)]}
    rendered = render_review_package(build_review_package(one))

    for line in body.splitlines():
        if line:
            assert f"    {line}" in rendered


def test_empty_shortlist_renders_a_sentence_not_a_traceback():
    rendered = render_review_package(build_review_package({"companies": [], "outreach": []}))
    assert "FINAL REVIEW PACKAGE — 0 companies" in rendered
    assert "nothing to review" in rendered


def test_package_files_are_written(tmp_path):
    records = build_review_package(result_with(2))
    markdown = tmp_path / "review_package.md"
    payload = tmp_path / "review_package.json"

    written = write_review_package(records, str(markdown), str(payload))

    assert written == [str(markdown), str(payload)]
    import json

    reloaded = json.loads(payload.read_text(encoding="utf-8"))
    assert [r["company_id"] for r in reloaded] == [r["company_id"] for r in records]
    assert "Why this company:" in markdown.read_text(encoding="utf-8")


def test_markdown_shows_the_missing_contact_notice():
    no_contact = {
        "companies": [company(1, fit=0.82, email="needs human review — no contact info")],
        "outreach": [],
    }
    markdown = render_markdown(build_review_package(no_contact))
    assert NO_CONTACT_TEXT in markdown
    assert "high-fit prospect (0.82)" in markdown
