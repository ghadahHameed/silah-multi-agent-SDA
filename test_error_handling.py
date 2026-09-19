"""Tests for the failure paths: bad files, bad credentials, bad API calls.

Every one of these used to surface as a raw traceback, or as a silent loss
of the rest of the batch. Offline: no key, no network, no SMTP.

Run:  pytest test_error_handling.py -q
"""

import json
import smtplib

import pytest

import orchestrator
import outreach_agent
import send_outreach
from outreach_agent import ContactResearch
from prospect_loader import ProspectDataError, load_prospects


# --------------------------------------------------------------------------- #
# Reading the prospect CSV
# --------------------------------------------------------------------------- #


def test_a_missing_csv_names_the_path(tmp_path):
    missing = str(tmp_path / "nope.csv")
    with pytest.raises(ProspectDataError, match="not found") as caught:
        load_prospects(missing)
    assert missing in str(caught.value)


def test_a_directory_instead_of_a_csv_is_reported_not_raised_raw(tmp_path):
    with pytest.raises(ProspectDataError):
        load_prospects(str(tmp_path))


def test_a_non_utf8_csv_says_so_instead_of_raising_unicodedecodeerror(tmp_path):
    path = tmp_path / "latin1.csv"
    path.write_bytes("company_id;company_name\nSA-1;Caf\xe9".encode("latin-1"))
    with pytest.raises(ProspectDataError, match="not valid UTF-8"):
        load_prospects(str(path))


def test_a_few_bad_rows_are_still_skipped_not_fatal(tmp_path):
    """The existing tolerance is preserved: bad rows warn, a bad file raises."""
    path = tmp_path / "mixed.csv"
    path.write_text(
        "company_id,company_name,industry,location,business_description,website,email,revenue_sar\n"
        ",No ID Co,Banking,Riyadh,desc,,,100\n"
        "SA-2,Good Co,Banking,Riyadh,desc,,,not-a-number\n",
        encoding="utf-8",
    )
    companies = load_prospects(str(path))
    assert [c["company_id"] for c in companies] == ["SA-2"]
    assert companies[0]["revenue_sar"] is None  # non-numeric revenue, not a crash


# --------------------------------------------------------------------------- #
# Reading a saved result in send_outreach
# --------------------------------------------------------------------------- #


def test_send_outreach_exits_on_a_missing_result_file(tmp_path, capsys):
    with pytest.raises(SystemExit) as caught:
        send_outreach.load_drafts(str(tmp_path / "gone.json"))
    assert caught.value.code == 1
    assert "No such file" in capsys.readouterr().out


def test_send_outreach_exits_on_malformed_json(tmp_path, capsys):
    path = tmp_path / "broken.json"
    path.write_text("{not json at all", encoding="utf-8")
    with pytest.raises(SystemExit):
        send_outreach.load_drafts(str(path))
    assert "not valid JSON" in capsys.readouterr().out


def test_send_outreach_exits_on_json_of_the_wrong_shape(tmp_path, capsys):
    path = tmp_path / "list.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(SystemExit):
        send_outreach.load_drafts(str(path))
    assert "not a pipeline result" in capsys.readouterr().out


def test_send_outreach_tolerates_a_draft_whose_company_is_missing(tmp_path):
    """A draft with no matching company entry gets to_email None, not a KeyError."""
    path = tmp_path / "result.json"
    path.write_text(json.dumps({
        "outreach": [{"company_id": "GONE", "company_name": "X", "outreach_status": "DRAFT",
                      "email_subject": "s", "email_body": "b"}],
        "companies": [],
    }), encoding="utf-8")
    drafts = send_outreach.load_drafts(str(path))
    assert drafts[0]["to_email"] is None


# --------------------------------------------------------------------------- #
# SMTP failures, told apart
# --------------------------------------------------------------------------- #


class FakeSMTP:
    """Stands in for smtplib.SMTP; raises whatever the test asks for."""

    def __init__(self, raise_on_login=None, raise_on_send=None):
        self.raise_on_login = raise_on_login
        self.raise_on_send = raise_on_send
        self.quit_called = False
        self.timeout = None

    def __call__(self, host, port, timeout=None):
        self.host, self.port, self.timeout = host, port, timeout
        return self

    def starttls(self):
        pass

    def login(self, user, password):
        if self.raise_on_login:
            raise self.raise_on_login

    def send_message(self, msg):
        if self.raise_on_send:
            raise self.raise_on_send

    def quit(self):
        self.quit_called = True


def send(monkeypatch, fake):
    monkeypatch.setattr(smtplib, "SMTP", fake)
    return outreach_agent.send_actual_email(
        "me@gmail.com", "sixteencharacter", "you@example.com", "Subject", "Body"
    )


def test_smtp_auth_failure_says_use_an_app_password(monkeypatch, capsys):
    fake = FakeSMTP(raise_on_login=smtplib.SMTPAuthenticationError(535, b"nope"))
    assert send(monkeypatch, fake) is False
    out = capsys.readouterr().out
    assert "rejected the login" in out and "app password" in out


def test_smtp_refused_recipient_names_the_recipient(monkeypatch, capsys):
    fake = FakeSMTP(raise_on_send=smtplib.SMTPRecipientsRefused({"you@example.com": (550, b"no")}))
    assert send(monkeypatch, fake) is False
    assert "refused the recipient" in capsys.readouterr().out


def test_smtp_connection_failure_points_at_the_host(monkeypatch, capsys):
    fake = FakeSMTP(raise_on_login=OSError("network unreachable"))
    assert send(monkeypatch, fake) is False
    out = capsys.readouterr().out
    assert "Could not reach" in out and "smtp.gmail.com" in out


def test_a_successful_send_still_returns_true_and_closes(monkeypatch):
    fake = FakeSMTP()
    assert send(monkeypatch, fake) is True
    assert fake.quit_called
    assert fake.timeout == outreach_agent.SMTP_TIMEOUT_SECONDS  # never hang forever


def test_a_failing_quit_does_not_mask_a_successful_send(monkeypatch):
    fake = FakeSMTP()

    def _bad_quit():
        raise smtplib.SMTPServerDisconnected("half open")

    fake.quit = _bad_quit
    assert send(monkeypatch, fake) is True


def test_simulation_mode_is_unchanged_without_a_password(monkeypatch, capsys):
    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP(raise_on_login=AssertionError("must not connect")))
    assert outreach_agent.send_actual_email("me@gmail.com", "", "you@x.com", "s", "b") is True
    assert "Simulation Mode" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# A failed draft never costs the rest of the batch
# --------------------------------------------------------------------------- #


def test_agent3_degrades_one_failed_draft_to_review(monkeypatch):
    def _boom(inputs):
        raise ConnectionError("api down")

    monkeypatch.setattr(outreach_agent, "_invoke_chain", _boom)
    record = outreach_agent.run_outreach_agent(
        ContactResearch(company_id="C1", company_name="Reachable Co",
                        company_email="hi@example.com", research_status="found_in_dataset"),
        "FrameFlow", "Ghadah", "Silah AI", "g@example.com", "+966",
    )
    assert record.outreach_status == "REVIEW"
    assert "ConnectionError" in record.status_reason
    assert record.email_body is None


def test_run_outreach_keeps_going_when_one_company_fails(monkeypatch):
    calls = []

    def _flaky(contact, *args, **kwargs):
        calls.append(contact.company_id)
        if contact.company_id == "C2":
            raise RuntimeError("unexpected")
        return outreach_agent.OutreachResult(
            company_id=contact.company_id, company_name=contact.company_name,
            outreach_status="DRAFT", status_reason="ok", email_subject="s", email_body="b",
        )

    monkeypatch.setattr(orchestrator, "run_outreach_agent", _flaky)
    result = {
        "sender_info": {"name": "G", "company_name": "S", "email": "g@x.com", "phone": "+1"},
        "product": {"name": "FrameFlow"},
        "companies": [
            {"company_id": "C1", "company_name": "One", "email": "a@x.com"},
            {"company_id": "C2", "company_name": "Two", "email": "b@x.com"},
            {"company_id": "C3", "company_name": "Three", "email": "c@x.com"},
        ],
    }

    outreach = orchestrator.run_outreach(result)

    assert calls == ["C1", "C2", "C3"]  # the failure did not stop the loop
    assert [r["outreach_status"] for r in outreach] == ["DRAFT", "REVIEW", "DRAFT"]
    assert "RuntimeError" in outreach[1]["status_reason"]


def test_run_outreach_rejects_a_result_that_is_not_a_pipeline_result():
    with pytest.raises(ValueError, match="run_pipeline"):
        orchestrator.run_outreach({"companies": []})


# --------------------------------------------------------------------------- #
# Agent 1 enforces its own taxonomy
# --------------------------------------------------------------------------- #


def test_agent1_drops_industries_outside_its_taxonomy(caplog):
    import product_agent

    kept = product_agent._known_industries_only(
        ["Cybersecurity", "Underwater Basket Weaving", "software", "Software"]
    )
    assert kept == ["Cybersecurity", "Software"]  # unknown dropped, case fixed, duplicate removed
    assert "not in the taxonomy" in caplog.text


def test_agent1_taxonomy_filter_handles_nothing_at_all():
    import product_agent

    assert product_agent._known_industries_only([]) == []
    assert product_agent._known_industries_only(None) == []
