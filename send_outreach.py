"""Send an email that Agent 3 already drafted, after you have read it.

The pipeline never sends (orchestrator rule 4): ``run_pipeline`` saves drafts
with ``outreach_status: "DRAFT"``. This script is the deliberate second step.
It sends the exact text that was drafted and reviewed, so nothing is
regenerated and no new API call is made.

Credentials come from the environment (.env), never from the command line:

    SILAH_SMTP_SENDER_EMAIL   the Gmail account that does the sending
    SILAH_SMTP_APP_PASSWORD   that account's Google App Password, not the
                              account password (Google blocks plain logins)

Without a real app password this script REFUSES to run. It deliberately does
not fall through to ``send_actual_email``'s simulation mode, which returns
success without sending and would leave you thinking mail went out.

Usage:
    python send_outreach.py <result.json>                  # list the drafts
    python send_outreach.py <result.json> --company SA-001 # send that one
    python send_outreach.py <result.json> --all            # send every draft
"""

import argparse
import json
import os
import sys

from dotenv import load_dotenv

from outreach_agent import send_actual_email

load_dotenv()

PLACEHOLDER_PASSWORDS = {"", "DUMMY_PASSWORD", "changeme", "sk-...", "..."}


def load_drafts(path: str) -> list:
    """The DRAFT records from a saved run_pipeline result."""
    with open(path, encoding="utf-8") as handle:
        result = json.load(handle)
    drafts = [r for r in result.get("outreach", []) if r.get("outreach_status") == "DRAFT"]
    by_id = {c["company_id"]: c for c in result.get("companies", [])}
    for draft in drafts:
        # The address Agent 2 had on file; adapt_agent2_company already proved
        # it is a real address (a DRAFT is only produced when it is).
        draft["to_email"] = by_id.get(draft["company_id"], {}).get("email")
    return drafts


def credentials() -> tuple:
    """(sender_email, app_password), or exit with what is missing and why."""
    sender = os.getenv("SILAH_SMTP_SENDER_EMAIL", "").strip()
    password = os.getenv("SILAH_SMTP_APP_PASSWORD", "").strip()
    missing = []
    if not sender:
        missing.append("SILAH_SMTP_SENDER_EMAIL (the Gmail account to send from)")
    if password in PLACEHOLDER_PASSWORDS:
        missing.append("SILAH_SMTP_APP_PASSWORD (a Google App Password, 16 characters)")
    if missing:
        print("Cannot send. Missing credentials in .env:")
        for item in missing:
            print(f"  - {item}")
        print()
        print("Get an App Password at https://myaccount.google.com/apppasswords")
        print("(it needs 2-Step Verification on the account first), then add both")
        print("lines to .env and run this again. Nothing was sent.")
        sys.exit(1)
    return sender, password


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", help="the result.json saved by a pipeline run")
    parser.add_argument("--company", help="company_id to send to")
    parser.add_argument("--all", action="store_true", help="send every draft")
    args = parser.parse_args()

    drafts = load_drafts(args.result)
    if not drafts:
        print("No DRAFT records in that result; nothing to send.")
        return

    if not args.company and not args.all:
        print(f"{len(drafts)} draft(s) in {args.result}:\n")
        for draft in drafts:
            print(f"  {draft['company_id']:14s} {draft['company_name']:28s} -> {draft['to_email']}")
            print(f"  {'':14s} Subject: {draft['email_subject']}")
        print("\nRe-run with --company <id> to send one, or --all to send every draft.")
        return

    chosen = drafts if args.all else [d for d in drafts if d["company_id"] == args.company]
    if not chosen:
        print(f"No draft for company_id {args.company!r}.")
        sys.exit(1)

    sender, password = credentials()  # exits if absent; never silently simulates

    for draft in chosen:
        to_email = draft.get("to_email")
        if not to_email:
            print(f"[SKIP] {draft['company_name']}: no address on file.")
            continue
        print(f"\nSending to {draft['company_name']} <{to_email}>")
        print(f"  Subject: {draft['email_subject']}")
        sent = send_actual_email(sender, password, to_email, draft["email_subject"], draft["email_body"])
        print("  [SENT]" if sent else "  [FAILED] see the SMTP error above")


if __name__ == "__main__":
    main()
