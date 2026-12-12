"""Tests for the approval checkpoint and the drafted-email content check.

Offline like the rest of the suite. The send function is a recording fake, so
these tests prove which branch reaches it without SMTP being configured at
all, and the audit log is written to a tmp_path.

Run with:  pytest test_approval.py
"""

import json
import pathlib

import pytest

from approval import (
    AWAITING,
    DEFAULT_AUDIT_LOG_PATH,
    EXECUTED,
    FAILED,
    REJECTED,
    append_audit_entry,
    create_approval_checkpoint,
    evaluate_draft,
    format_content_warning,
    resume_after_approval,
)

SENDER = {"name": "Aisha Al-Otaibi", "company_name": "Silah", "email": "a@example.com"}

CLEAN_BODY = (
    "Hello team,\n\n"
    "We build reusable steel bottles and think they would suit your retail range.\n"
    "Happy to send samples if that is useful.\n\n"
    "Best regards,\nAisha Al-Otaibi\nSilah"
)

DRAFT = {
    "company_id": "SA-001",
    "company_name": "Test Company",
    "email_subject": "A proposal for Test Company",
    "email_body": CLEAN_BODY,
    "to_email": "demo@example.com",
}


class RecordingSend:
    """Stands in for the real send call and counts how often it was reached."""

    def __init__(self, result=True):
        self.calls = []
        self.result = result

    def __call__(self, draft):
        self.calls.append(draft)
        return self.result


def events(checkpoint, name):
    return [entry for entry in checkpoint["audit_log"] if entry["event"] == name]


# --------------------------------------------------------------------------- #
# The checkpoint
# --------------------------------------------------------------------------- #


def test_checkpoint_starts_awaiting_and_sends_nothing():
    checkpoint = create_approval_checkpoint("Test Company", DRAFT)
    assert checkpoint["status"] == AWAITING
    assert checkpoint["pending_action"] == {"tool": "send_outreach", "draft": DRAFT}
    assert events(checkpoint, "approval_requested")


def test_rejection_never_reaches_the_send_call():
    send = RecordingSend()
    checkpoint = resume_after_approval(
        create_approval_checkpoint("Test Company", DRAFT), False, "Ghadah", send=send
    )
    assert send.calls == []
    assert checkpoint["status"] == REJECTED
    assert checkpoint["reviewer"] == "Ghadah"
    (rejected,) = events(checkpoint, "approval_rejected")
    assert rejected["reviewer"] == "Ghadah"
    assert rejected["timestamp"]
    assert not events(checkpoint, "action_executed")


def test_approval_sends_exactly_once_and_logs_the_decision():
    send = RecordingSend()
    checkpoint = resume_after_approval(
        create_approval_checkpoint("Test Company", DRAFT), True, "Ghadah", send=send
    )
    assert len(send.calls) == 1
    assert send.calls[0] == DRAFT
    assert checkpoint["status"] == EXECUTED
    (granted,) = events(checkpoint, "approval_granted")
    assert granted["reviewer"] == "Ghadah"
    assert granted["timestamp"]
    (executed,) = events(checkpoint, "action_executed")
    assert executed["result"] is True
    # The decision is timestamped on the record as well as in the trail.
    assert checkpoint["decided_at"]


def test_a_send_that_reports_no_delivery_is_not_logged_as_executed():
    send = RecordingSend(result=False)
    checkpoint = resume_after_approval(
        create_approval_checkpoint("Test Company", DRAFT), True, "Ghadah", send=send
    )
    assert len(send.calls) == 1
    # The approval happened; the delivery did not. "executed" is reserved for
    # mail that actually went out.
    assert checkpoint["status"] == FAILED
    assert events(checkpoint, "approval_granted")
    (executed,) = events(checkpoint, "action_executed")
    assert executed["result"] is False


def test_resuming_a_decided_checkpoint_does_not_send_again():
    send = RecordingSend()
    checkpoint = resume_after_approval(
        create_approval_checkpoint("Test Company", DRAFT), True, "Ghadah", send=send
    )
    resume_after_approval(checkpoint, True, "Someone Else", send=send)
    assert len(send.calls) == 1
    assert checkpoint["status"] == EXECUTED
    assert events(checkpoint, "duplicate_resume_ignored")


def test_a_rejected_checkpoint_cannot_be_approved_afterwards():
    send = RecordingSend()
    checkpoint = resume_after_approval(
        create_approval_checkpoint("Test Company", DRAFT), False, "Ghadah", send=send
    )
    resume_after_approval(checkpoint, True, "Ghadah", send=send)
    assert send.calls == []
    assert checkpoint["status"] == REJECTED


def test_a_failing_send_is_recorded_as_a_failure_not_a_send():
    def boom(draft):
        raise RuntimeError("smtp refused the login")

    checkpoint = resume_after_approval(
        create_approval_checkpoint("Test Company", DRAFT), True, "Ghadah", send=boom
    )
    assert checkpoint["status"] == FAILED
    # The approval still happened and is still on the record; only the
    # delivery failed, and the trail says which.
    assert events(checkpoint, "approval_granted")
    (failed,) = events(checkpoint, "action_failed")
    assert "smtp refused the login" in failed["error"]
    assert not events(checkpoint, "action_executed")


def test_the_content_check_is_logged_on_the_checkpoint():
    evaluation = evaluate_draft(CLEAN_BODY, "a reason", SENDER)
    checkpoint = create_approval_checkpoint("Test Company", DRAFT, evaluation=evaluation)
    assert checkpoint["content_check"] == evaluation
    (logged,) = events(checkpoint, "content_check")
    assert logged["passed"] is True
    assert logged["issues"] == []


# --------------------------------------------------------------------------- #
# The audit log
# --------------------------------------------------------------------------- #


def test_audit_log_appends_one_json_line_per_checkpoint(tmp_path):
    path = tmp_path / "audit.jsonl"
    for approved in (True, False):
        checkpoint = resume_after_approval(
            create_approval_checkpoint("Test Company", DRAFT), approved, "Ghadah",
            send=RecordingSend(),
        )
        assert append_audit_entry(checkpoint, path=str(path)) is True

    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first, second = (json.loads(line) for line in lines)
    assert first["status"] == EXECUTED
    assert second["status"] == REJECTED
    for entry in (first, second):
        assert entry["reviewer"] == "Ghadah"
        assert entry["logged_at"]
        assert entry["pending_action"]["draft"]["email_subject"] == DRAFT["email_subject"]


def test_an_unwritable_audit_log_is_reported_not_raised(tmp_path):
    # A directory where the file should be: open() for append fails, and the
    # demo has to survive it rather than lose the run.
    path = tmp_path / "audit.jsonl"
    path.mkdir()
    checkpoint = create_approval_checkpoint("Test Company", DRAFT)
    assert append_audit_entry(checkpoint, path=str(path)) is False


def test_the_default_log_path_is_the_gitignored_runtime_file():
    assert DEFAULT_AUDIT_LOG_PATH == "approval_audit_log.jsonl"
    gitignore = pathlib.Path(__file__).with_name(".gitignore")
    assert DEFAULT_AUDIT_LOG_PATH in gitignore.read_text(encoding="utf-8").split()


# --------------------------------------------------------------------------- #
# evaluate_draft
# --------------------------------------------------------------------------- #


def test_a_clean_draft_passes():
    result = evaluate_draft(CLEAN_BODY, "IT services to enterprise clients", SENDER)
    assert result == {"passed": True, "issues": []}


@pytest.mark.parametrize("phrase", [
    "as previously mentioned", "as discussed", "as we discussed", "as agreed",
    "has been sent", "was sent", "already sent", "we have sent",
])
def test_prior_contact_language_is_flagged(phrase):
    body = CLEAN_BODY.replace("We build", f"{phrase.capitalize()}, we build")
    result = evaluate_draft(body, "a reason", SENDER)
    assert result["passed"] is False
    assert any(phrase in issue for issue in result["issues"])


def test_prior_contact_language_is_caught_whatever_its_case():
    body = CLEAN_BODY.replace("We build", "As Discussed, we build")
    result = evaluate_draft(body, "a reason", SENDER)
    assert result["passed"] is False
    assert "as discussed" in result["issues"][0]


def test_a_draft_without_the_senders_name_is_flagged():
    body = CLEAN_BODY.replace("Aisha Al-Otaibi", "The Team")
    result = evaluate_draft(body, "a reason", SENDER)
    assert result["passed"] is False
    assert ["Draft does not include the sender's name"] == result["issues"]


def test_a_blank_sender_name_is_flagged_rather_than_matching_everything():
    result = evaluate_draft(CLEAN_BODY, "a reason", {"name": ""})
    assert result["passed"] is False
    assert "sender's name" in result["issues"][0]


def test_a_very_short_draft_is_flagged():
    result = evaluate_draft("Aisha Al-Otaibi", "a reason", SENDER)
    assert result["passed"] is False
    assert "Draft body is suspiciously short" in result["issues"]


def test_an_empty_draft_is_flagged_and_does_not_raise():
    result = evaluate_draft("", "a reason", SENDER)
    assert result["passed"] is False
    assert len(result["issues"]) == 2  # no sender name, and too short


def test_the_warning_names_every_issue_and_tells_the_reviewer_what_to_do():
    body = CLEAN_BODY.replace("We build", "As discussed, we build")
    warning = format_content_warning(evaluate_draft(body, "a reason", SENDER))
    assert "CONTENT CHECK FLAGGED THIS DRAFT" in warning
    assert "as discussed" in warning
    assert "Review carefully before approving." in warning


def test_a_passing_check_prints_no_warning():
    assert format_content_warning(evaluate_draft(CLEAN_BODY, "a reason", SENDER)) == ""
    assert format_content_warning(None) == ""


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
