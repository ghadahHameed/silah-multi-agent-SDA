"""Human approval checkpoints and an automated content check for Agent 3's drafts.

Two things sit between a drafted email and a sent one, and neither of them
scores, drafts or sends anything itself:

* **The approval checkpoint.** ``create_approval_checkpoint`` freezes a draft
  as a pending action, and ``resume_after_approval`` is the only thing that
  can unfreeze it. The send call lives inside the approved branch, so a
  rejected draft cannot reach it, and a checkpoint that has already been
  resumed refuses to run a second time. Every decision records who made it
  and when, and the finished checkpoint is appended to
  ``approval_audit_log.jsonl`` -- one line per company per run.

* **The content check.** ``evaluate_draft`` reads a drafted body and flags
  language a human should look at before approving: claims of prior contact
  or of mail already sent, a missing sender name, a body too short to be a
  real email. It does **not** block sending. It prints a warning above the
  draft and the reviewer still makes the call, which is the same division of
  labour the rest of the system uses.

Nothing here touches Agent 2's scoring: it reads finished drafts and writes
a log.
"""

import json
import logging
import re
import uuid
from datetime import datetime, timezone

logger = logging.getLogger("silah.approval")

# Appended to, never rewritten: a run adds its lines to whatever is already
# there. Gitignored like the other runtime logs.
DEFAULT_AUDIT_LOG_PATH = "approval_audit_log.jsonl"

# Phrases that assert something about the history of the conversation. Agent 3
# writes cold outreach, so every one of these is false by construction when it
# appears: there was no prior discussion, and nothing has been sent before.
FORBIDDEN_PHRASES = [
    "as discussed", "as we discussed", "as previously mentioned", "as agreed",
    "has been sent", "was sent", "already sent", "we have sent",
]

# Template slots the model left unfilled: "[Your Name]", "{company}",
# "<Recipient>". A draft with one of these would go out visibly unfinished.
PLACEHOLDER_PATTERN = re.compile(r"\[[^\]\n]{1,40}\]|\{[^}\n]{1,40}\}|<[A-Za-z][^>\n]{0,40}>")

# Shorter than this is not a failed draft so much as a non-draft: a truncated
# generation, or a model that answered with an apology.
MIN_DRAFT_BODY_CHARS = 50

AWAITING, EXECUTED, REJECTED, FAILED = (
    "awaiting_approval", "executed", "rejected", "execution_failed",
)


def _now() -> str:
    """An absolute, sortable timestamp. UTC, so logs from anywhere line up."""
    return datetime.now(timezone.utc).isoformat()


def _event(event: str, **fields) -> dict:
    """One audit entry: what happened, when, and whatever names it needs."""
    return {"event": event, "timestamp": _now(), **fields}


# --------------------------------------------------------------------------- #
# The content check
# --------------------------------------------------------------------------- #


def evaluate_draft(draft_body: str, agent2_reason: str, sender_info: dict) -> dict:
    """Flag things a reviewer should see before approving. Returns {"passed", "issues"}.

    Advisory only. Nothing downstream refuses to send on a failed check; the
    result is printed above the draft and recorded in the audit log, so the
    log shows both what was flagged and whether it was approved anyway.

    ``agent2_reason`` is the qualification verdict this draft was written
    from. It is accepted as the grounding context for the check and carried
    into the log; no rule currently fails a draft on it, because that text is
    Agent 2's own wording and not something the email is obliged to quote.
    """
    text = str(draft_body or "").lower()
    issues = []

    hits = [phrase for phrase in FORBIDDEN_PHRASES if phrase in text]
    if hits:
        issues.append(f"Contains prior-contact/already-sent language: {hits}")

    # Grounding: the email has to say who it is from. A draft that does not
    # name the real sender is either inventing one or signing off blank.
    sender_name = str((sender_info or {}).get("name") or "").strip().lower()
    if not sender_name or sender_name not in text:
        issues.append("Draft does not include the sender's name")

    placeholders = PLACEHOLDER_PATTERN.findall(str(draft_body or ""))
    if placeholders:
        issues.append(f"Contains unfilled placeholders: {placeholders[:3]}")

    if len(str(draft_body or "").strip()) < MIN_DRAFT_BODY_CHARS:
        issues.append("Draft body is suspiciously short")

    return {"passed": not issues, "issues": issues}


def format_content_warning(evaluation: dict, indent: str = "") -> str:
    """The warning block for a failed check, or "" when it passed or was not run."""
    if not evaluation or evaluation.get("passed", True):
        return ""
    # ASCII only. The Windows console this demo runs on is cp1256, which has
    # no warning sign, and a UnicodeEncodeError mid-review would take the run
    # down over a decoration.
    lines = [f"{indent}[!] CONTENT CHECK FLAGGED THIS DRAFT:"]
    lines += [f"{indent}  {issue}" for issue in evaluation.get("issues") or []]
    lines.append(f"{indent}  Review carefully before approving.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# The approval checkpoint
# --------------------------------------------------------------------------- #


def create_approval_checkpoint(company_name: str, draft: dict, evaluation: dict = None,
                               run_id: str = None) -> dict:
    """Freeze a draft as a pending send, awaiting a human decision.

    The returned checkpoint is the whole record of that decision: the action
    that is waiting, and an audit log that grows by one entry per thing that
    happens to it. ``evaluation`` is an ``evaluate_draft`` result, logged here
    so the record shows what the reviewer was warned about before they
    answered.
    """
    checkpoint = {
        "status": AWAITING,
        "company_name": company_name,
        "run_id": run_id or "",
        "pending_action": {"tool": "send_outreach", "draft": draft},
        "audit_log": [_event("approval_requested", company_name=company_name)],
    }
    if evaluation is not None:
        checkpoint["content_check"] = evaluation
        checkpoint["audit_log"].append(_event(
            "content_check",
            passed=bool(evaluation.get("passed")),
            issues=list(evaluation.get("issues") or []),
        ))
    return checkpoint


def _default_send(draft: dict):
    """The production send path, used when the caller passes no other one.

    Imported inside the function so this module stays importable, and
    testable, without SMTP configuration.
    """
    import send_outreach

    sender, password = send_outreach.credentials()
    return send_outreach.send_actual_email(
        sender, password, draft.get("to_email"),
        draft.get("email_subject"), draft.get("email_body"),
    )


def resume_after_approval(checkpoint: dict, approved: bool, reviewer: str, send=None) -> dict:
    """Record the decision and, only on approval, perform the pending send once.

    The send call is reached from exactly one place -- the approved branch
    below -- so a rejection cannot send, and a checkpoint that is no longer
    ``awaiting_approval`` is refused rather than replayed. A final status of
    ``executed`` therefore means the mail was delivered, and nothing else
    does. ``send`` is the
    callable that does the sending: it takes the draft and returns whether it
    was delivered, and defaults to ``send_outreach``'s own function.

    Mutates and returns the checkpoint, so the caller holds the final record.
    """
    if checkpoint.get("status") != AWAITING:
        # Already decided. Log the attempt instead of acting on it: a replay
        # is a bug worth seeing in the audit trail, not a second email.
        checkpoint.setdefault("audit_log", []).append(_event(
            "duplicate_resume_ignored", reviewer=reviewer, status=checkpoint.get("status"),
        ))
        logger.warning("resume_after_approval called again on a %s checkpoint for %s",
                       checkpoint.get("status"), checkpoint.get("company_name"))
        return checkpoint

    checkpoint["reviewer"] = reviewer
    checkpoint["decided_at"] = _now()

    if not approved:
        checkpoint["status"] = REJECTED
        checkpoint["audit_log"].append(_event("approval_rejected", reviewer=reviewer))
        return checkpoint

    checkpoint["status"] = EXECUTED
    checkpoint["audit_log"].append(_event("approval_granted", reviewer=reviewer))
    draft = (checkpoint.get("pending_action") or {}).get("draft") or {}
    try:
        result = (send or _default_send)(draft)
    except Exception as error:
        # The decision stands and is logged either way; what failed was the
        # delivery, and the log has to say which of the two it was.
        checkpoint["status"] = FAILED
        checkpoint["audit_log"].append(_event(
            "action_failed", error=f"{error.__class__.__name__}: {error}",
        ))
        return checkpoint
    checkpoint["audit_log"].append(_event("action_executed", result=result))
    if not result:
        # The send function ran and reported that nothing was delivered (a
        # refused login, an unreachable server). Leaving the status at
        # "executed" would read, months later, as "this email went out".
        checkpoint["status"] = FAILED
    return checkpoint


def append_audit_entry(checkpoint: dict, path: str = DEFAULT_AUDIT_LOG_PATH) -> bool:
    """Append one checkpoint's final state to the JSONL audit log.

    Returns whether the line was written. A log that cannot be written is
    reported and stepped over: losing the record of a send is bad, losing the
    demo in front of an audience over a file handle is worse.
    """
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"logged_at": _now(), **checkpoint}, ensure_ascii=False) + "\n")
        return True
    except OSError as error:
        logger.warning("could not append to %s (%s): %s", path, error.__class__.__name__, error)
        return False


def new_run_id() -> str:
    """A short id shared by every checkpoint from one run of the demo."""
    return uuid.uuid4().hex[:12]
