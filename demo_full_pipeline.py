"""Interactive end-to-end demo of the whole SILAH pipeline, with a real email.

You type your product and sender details, all three agents really run, the
drafted emails are shown for approval, and the ones you approve are actually
sent.

DEMO MODE — read this before running it in front of anyone:

Every email this script sends goes to one address you configure, never to the
company addresses that come out of the dataset. Those are shown in each draft
for realism and are never used as a recipient. Two .env variables decide where
the mail actually lands:

* ``DEMO_RECIPIENT_EMAIL_OVERRIDE`` — if set, this is the recipient. Use it to
  stand in for a company inbox when you want the demo to look like real
  outreach arriving somewhere other than your own mailbox.
* ``SILAH_SMTP_SENDER_EMAIL`` — the fallback when no override is set, and also
  the address everything is sent *from*, so a plain run mails you.

Whichever resolves, the script prints it at startup and again on every draft,
and refuses to run at all if the resolved recipient is empty.

Nothing here reimplements the pipeline. It calls the same functions the
production entry points call: ``orchestrator.run_pipeline`` (Agent 1 ->
``adapt_agent1_output`` -> Agent 2 -> Agent 3), and ``send_outreach``'s own
credential check and its ``send_actual_email`` for delivery. No
mocks, no fakes, real API calls.

Two things wrap around that flow without changing it. Every drafted email is
run through ``approval.evaluate_draft`` before it is shown, and anything it
flags is printed above the draft as a warning — it never blocks a send, the
reviewer still decides. And every decision goes through an approval
checkpoint (``approval.create_approval_checkpoint`` /
``resume_after_approval``), which is what actually calls the send function,
so a rejection cannot reach it and an approval cannot run twice. The finished
checkpoint of each company, with the reviewer's name and a timestamped trail,
is appended to ``approval_audit_log.jsonl``.

Run with:  python demo_full_pipeline.py
"""

import logging
import os
import sys
import textwrap

from dotenv import load_dotenv

import send_outreach
from approval import (
    DEFAULT_AUDIT_LOG_PATH,
    append_audit_entry,
    create_approval_checkpoint,
    format_content_warning,
    new_run_id,
    resume_after_approval,
)
from orchestrator import run_pipeline
from qualification_agent import DEFAULT_LOG_PATH, DEFAULT_PROSPECTS_CSV
from review_package import print_review_package

load_dotenv()

# Where every email in this demo actually goes. Both come from the environment;
# no address is ever written down here. The override wins when it is set, so a
# demo can be pointed at a stand-in "company" inbox; otherwise the mail goes to
# the sending account itself, which makes a run a message to yourself.
DEMO_RECIPIENT_OVERRIDE = os.getenv("DEMO_RECIPIENT_EMAIL_OVERRIDE", "").strip()
DEMO_SENDER_EMAIL = os.getenv("SILAH_SMTP_SENDER_EMAIL", "").strip()
DEMO_RECIPIENT_EMAIL = DEMO_RECIPIENT_OVERRIDE or DEMO_SENDER_EMAIL

CITIES = ("Riyadh", "Jeddah", "Dammam")
TOP_N_MIN, TOP_N_MAX, TOP_N_DEFAULT = 1, 5, 3
RULE = "-" * 36


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #


def ask(prompt: str) -> str:
    """One required answer, re-asked until it is not blank."""
    while True:
        value = input(f"{prompt}: ").strip()
        if value:
            return value
        print("  This one is required.")


def ask_city() -> str:
    """A city from the three in the dataset, spelled the way the data spells it."""
    choices = {city.casefold(): city for city in CITIES}
    while True:
        value = input(f"Target city ({', '.join(CITIES[:-1])}, or {CITIES[-1]}): ").strip()
        city = choices.get(value.casefold())
        if city:
            return city
        print(f"  Pick one of: {', '.join(CITIES)}")


def ask_top_n() -> int:
    """How many companies to shortlist: 1-5, blank for the default."""
    while True:
        raw = input(f"How many companies to show? ({TOP_N_MIN}-{TOP_N_MAX}) [{TOP_N_DEFAULT}]: ").strip()
        if not raw:
            return TOP_N_DEFAULT
        try:
            value = int(raw)
        except ValueError:
            print(f"  {raw!r} is not a whole number.")
            continue
        if TOP_N_MIN <= value <= TOP_N_MAX:
            return value
        print(f"  Enter a number between {TOP_N_MIN} and {TOP_N_MAX}.")


def ask_yes(prompt: str) -> bool:
    """Approval. Anything that is not a clear yes counts as no."""
    return input(f"{prompt} (y/n): ").strip().lower() in ("y", "yes")


def collect_inputs() -> tuple:
    """(pipeline answers, reviewer name). The reviewer is asked once, first.

    It is not a pipeline input: it is the name recorded against every
    approval and rejection in this run's audit log, so it is collected here
    and kept out of the dict that goes to ``run_pipeline``.
    """
    print("=" * 72)
    print("SILAH - full pipeline demo")
    print("=" * 72)
    # Say where the mail goes before anyone types anything, so nobody has to
    # infer it from the approval prompt later.
    print(f"Approved drafts will be sent to: {DEMO_RECIPIENT_EMAIL}")
    if DEMO_RECIPIENT_OVERRIDE:
        print("  via DEMO_RECIPIENT_EMAIL_OVERRIDE, standing in for a company inbox")
    else:
        print("  the sending account itself, so this run mails you")
    print()
    reviewer = ask("Your name (for the approval log)")
    print(f"  Every decision in this run will be recorded against {reviewer} "
          f"in {DEFAULT_AUDIT_LOG_PATH}.")
    print()
    return {
        "product_name": ask("Product name"),
        "product_description": ask("Product description"),
        "sender_name": ask("Sender name"),
        "sender_company_name": ask("Sender company name"),
        "sender_email": ask("Sender email"),
        "sender_phone": ask("Sender phone number"),
        "preferred_city": ask_city(),
        "requested_company_count": ask_top_n(),
    }, reviewer


# --------------------------------------------------------------------------- #
# The pipeline
# --------------------------------------------------------------------------- #


def run_with_one_clarification(answers: dict) -> dict:
    """Run the real pipeline; if an agent asks for clarification, ask once and retry.

    Mirrors the existing Agent 2 demo: one retry, never an open loop. The
    answer is appended to the product description as "Typical buyer: ..."
    exactly as that flow does it, so the agents see the same shape of text.
    """
    result = run_pipeline(**answers, csv_path=DEFAULT_PROSPECTS_CSV, log_path=DEFAULT_LOG_PATH)
    if not result["stopped_at"]:
        return result

    which = "Agent 1" if result["stopped_at"] == "agent1" else "Agent 2"
    print()
    print(f"{which} needs more detail before it can find companies:")
    print(f"  {result['clarification_question']}")
    extra = input("Additional detail: ").strip()
    if not extra:
        print("No additional detail given. Try a more specific product description.")
        return result

    answers = dict(answers)
    answers["product_description"] = (
        f"{answers['product_description'].rstrip('. ')}. Typical buyer: {extra}"
    )
    print(f"Re-running with: {answers['product_description']!r}")
    result = run_pipeline(**answers, csv_path=DEFAULT_PROSPECTS_CSV, log_path=DEFAULT_LOG_PATH)
    if result["stopped_at"]:
        print()
        print("Still not enough to go on. Try a more specific product description.")
    return result


def print_qualification(result: dict) -> None:
    print()
    print("=" * 72)
    print("PIPELINE RESULT")
    print("=" * 72)
    print(f"Target industries ({result['industry_inference_source']}): "
          f"{', '.join(result['icp_industries']) or 'none'}")
    print(f"Funnel: {result['funnel_summary']}")
    print()
    print(f"Top {len(result['companies'])} companies:")
    for rank, company in enumerate(result["companies"], start=1):
        print(f"  {rank}. {company['company_name']}  "
              f"fit {company['fit_score']:.2f} ({company['match_level']})")


# --------------------------------------------------------------------------- #
# Review and send
# --------------------------------------------------------------------------- #


def review_and_send(records: list, reviewer: str) -> tuple:
    """Show each draft, ask per draft, send the approved ones. Returns (sent, skipped).

    Runs off the review package's records, so the drafts are shown here in
    the same order and with the same text the reviewer has just read as a
    block, including the content-check warning.

    No send happens in this function. Each draft becomes an approval
    checkpoint, the y/n answer goes to ``resume_after_approval``, and that is
    the only thing that can reach the send call. Whatever it decides, the
    finished checkpoint is appended to the audit log before the next company.
    """
    # Checked once, before anything is shown, so the demo cannot get all the way
    # to an approval prompt and only then discover it cannot send. credentials()
    # exits with its own message naming exactly what is missing from .env.
    sender, password = send_outreach.credentials()

    def send(draft: dict) -> bool:
        # send_outreach.py's own sending function, reached through that module
        # so this demo and the production send path are provably the same
        # code. The recipient is DEMO_RECIPIENT_EMAIL, never the company's:
        # this is the one line that decides where the mail goes, and it does
        # not consult the dataset at all.
        return send_outreach.send_actual_email(
            sender, password, draft["to_email"], draft["email_subject"], draft["email_body"]
        )

    run_id = new_run_id()
    sent = skipped = 0
    for index, record in enumerate(records, start=1):
        print()
        print(f"=== DRAFT {index} of {len(records)} ===")
        print(f"Company: {record['company_name']}")
        print(f"To (real company contact on file): {record['contact_email']}")

        if not record["draft_email"]:
            # Agent 3 writes nothing when there is no address to write to; it
            # flags the company for contact research instead. Nothing to send,
            # and no checkpoint: there is no pending action to approve.
            print(textwrap.fill(record["draft_note"], width=72))
            print(RULE)
            skipped += 1
            continue

        print(f">>> DEMO MODE: this draft will actually be sent to {DEMO_RECIPIENT_EMAIL} instead <<<")
        warning = format_content_warning(record.get("content_check"))
        if warning:
            print(warning)
        print(f"Subject: {record['draft_email']['subject']}")
        print("Body:")
        print(record["draft_email"]["body"])
        print(RULE)

        checkpoint = create_approval_checkpoint(
            record["company_name"],
            {
                "company_id": record["company_id"],
                "company_name": record["company_name"],
                "email_subject": record["draft_email"]["subject"],
                "email_body": record["draft_email"]["body"],
                # Where it is really going, and the address it would have gone
                # to outside demo mode. Both, so the log is not misread later.
                "to_email": DEMO_RECIPIENT_EMAIL,
                "company_contact_on_file": record["contact_email"],
            },
            evaluation=record.get("content_check"),
            run_id=run_id,
        )

        approved = ask_yes(f"Send this draft to {DEMO_RECIPIENT_EMAIL}?")
        checkpoint = resume_after_approval(checkpoint, approved, reviewer, send=send)
        append_audit_entry(checkpoint)

        if checkpoint["status"] == "executed":
            print(f"Sent to {DEMO_RECIPIENT_EMAIL}. Approval by {reviewer} recorded.")
            sent += 1
        elif checkpoint["status"] == "rejected":
            print(f"Skipped. Rejection by {reviewer} recorded.")
            skipped += 1
        else:
            print("Not sent: see the SMTP error above. The attempt is recorded.")
            skipped += 1

    print()
    print(f"Approval trail for this run ({run_id}) appended to {DEFAULT_AUDIT_LOG_PATH}.")
    return sent, skipped


# --------------------------------------------------------------------------- #


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    # The resolved recipient is what matters: an override that is set but blank
    # falls back, and only an empty final answer stops the run.
    if not DEMO_RECIPIENT_EMAIL:
        print("No demo recipient is configured, so nothing could be sent.")
        print()
        print("Set one of these in .env:")
        print("  SILAH_SMTP_SENDER_EMAIL         the sending account; mail goes to you")
        print("  DEMO_RECIPIENT_EMAIL_OVERRIDE   optional, stands in for a company inbox")
        print()
        print("SILAH_SMTP_SENDER_EMAIL is needed either way, together with")
        print("SILAH_SMTP_APP_PASSWORD, because it is the account that sends.")
        sys.exit(1)

    answers, reviewer = collect_inputs()

    print()
    print("Running the pipeline. This makes real API calls and takes a minute...")
    result = run_with_one_clarification(answers)

    if result["stopped_at"]:
        return  # the clarification flow already explained why it stopped
    if not result["companies"]:
        print()
        print(f"No companies matched: {result['reason']}")
        return

    print_qualification(result)

    # The whole shortlist as one block -- contact, reasoning and draft per
    # company -- before a single approval prompt, so the reviewer judges the
    # package as a whole rather than one draft at a time.
    print()
    records = print_review_package(result, write=True)

    print()
    print("=" * 72)
    print(f"REVIEW - {len(records)} company/companies. Nothing has been sent yet.")
    print(f"Every approved draft goes to {DEMO_RECIPIENT_EMAIL}, not to the company.")
    print(f"Approving as: {reviewer}")
    print("=" * 72)
    sent, skipped = review_and_send(records, reviewer)

    print()
    print("=" * 72)
    print(f"DONE - {sent} sent to {DEMO_RECIPIENT_EMAIL}, {skipped} skipped.")
    print("=" * 72)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Nothing further was sent.")
        sys.exit(130)
    except EOFError:
        # stdin closed mid-question: this script is interactive, so say that
        # plainly rather than dumping a traceback.
        print("\nInput ended before the demo finished. Nothing further was sent.")
        print("Run it in a terminal where you can answer the questions.")
        sys.exit(1)
