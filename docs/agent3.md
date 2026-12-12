# Agent 3 — Outreach Agent

Agent 3 is the last stage of the SILAH multi-agent workflow. It writes one outreach email per
shortlisted company, signed with the sender's details from Agent 1. **It drafts; it does not
send on its own.** Sending is a separate, explicit step taken after a human has read the draft.

## Pipeline position

```text
Agent 1: Prospect Discovery        → sender_info (carried by the orchestrator)
    ↓
Agent 2: Qualification & Prioritization → companies (company_id, company_name, email, …)
    ↓  orchestrator.adapt_agent2_company
Agent 3: Outreach                   ← this component
    ↓
Drafts for human review → approval → send (separate step)
```

## Input

`run_outreach_agent(contact_data, product_name, sender_name, sender_company, sender_email,
sender_phone, sender_app_password="", *, dry_run=True, approve=None, product_description="")`

`contact_data` is a `ContactResearch`:

| Field | Value |
|---|---|
| `company_id` | from Agent 2 |
| `company_name` | from Agent 2 |
| `company_email` | the company's address, or `None` |
| `research_status` | `"found_in_dataset"` or `"no_contact_on_file"` when built by the orchestrator |
| `industry`, `business_description`, `website` | optional; the company's dataset row |
| `fit_reason` | optional; Agent 2's `reason` (why the company could buy) |

In the pipeline, `orchestrator.adapt_agent2_company` builds it. Agent 2 never leaves `email`
blank: when there is no address on file it writes a human-review sentence there instead.
`orchestrator.contact_email` checks that the value is shaped like an address, so that sentence
becomes `company_email=None` and is never mailed as if it were an address
(`test_contact_email_rejects_agent2s_human_review_note`). Agent 2's `reason` becomes
`fit_reason`; `fit_score` and `match_level` are not passed, so an email never talks about scores.
Agent 2's handoff does not carry the company's industry or description, so `run_pipeline`
reads them back from the same CSV (`orchestrator.load_company_profiles`, keyed by `company_id`).

## Output

An `OutreachResult` per company:

| `outreach_status` | When | `email_subject` / `email_body` |
|---|---|---|
| `DRAFT` | `dry_run=True` (the default) and the model produced an email | set |
| `REVIEW` | no company email: flagged for human research, **no model call is made** | `None` |
| `REVIEW` | the model call failed after retries (`"Draft failed (<ErrorType>). Needs human review."`) | `None` |
| `REVIEW` | the model did not return the email through its tool call | `None` |
| `SENT` | `dry_run=False`, approved, and `send_actual_email` returned `True` | set |
| `DRAFT` | `dry_run=False` but no real app password: not sent, no approval asked | set |
| `REVIEW` | `dry_run=False`, approved, but the SMTP send failed | set |
| `REVIEW` | `dry_run=False` and the reviewer rejected it | set |

`status_reason` explains each case in one sentence.

## How a draft is written

One LLM call per company with an address. The prompt holds the product name and description,
the company's name, address, industry, website and description, Agent 2's reason it fits, and
the sender block (name, company, email, phone). A missing field is sent as "not provided" and
the model is told to leave that topic out; company and product text is capped at 1,500
characters each and marked as untrusted data.

The system prompt (`SYSTEM_PROMPT`) asks for an email that is specific to the company's own
business, connects one need of theirs to one thing the product does, runs 110-170 words in
plain text, has one low-pressure call to action and a subject of at most 8 words, and signs off
with the full sender block. Its "No Evidence → No Claim" rules forbid invented statistics,
clients or results, any claim of prior contact, any mention of scores or how the company was
chosen, and placeholders. Temperature is 0.4. The tool call is forced
(`tool_choice="send_email_tool"`), so the model cannot answer in plain text and lose the draft.
That tool only formats the output and sends nothing.

- **Model.** `OPENAI_MODEL` from `.env`, default `gpt-5.6-luna`; `SILAH_OPENAI_API_KEY` is
  required. The client is built lazily, so importing the module needs no key.
- **Rate limit and retry.** Each call goes through the shared `ratelimit.LIMITER` and a
  `tenacity` retry (three attempts, exponential backoff with jitter). A missing key is not
  retried.
- **One failure does not fail the batch.** A failed call becomes a `REVIEW` record for that
  company (`test_agent3_degrades_one_failed_draft_to_review`), and `orchestrator.run_outreach`
  catches anything Agent 3 did not, so the remaining companies are still drafted
  (`test_run_outreach_keeps_going_when_one_company_fails`).

## Drafting vs. sending

`orchestrator.run_pipeline` always calls Agent 3 with `dry_run=True`, no `approve` callback and
no app password, so a pipeline run drafts but never sends and never prompts on stdin
(`test_pipeline_never_sends_and_never_prompts`). Agent 3 is not called at all when Agent 1 or
Agent 2 stops for clarification, or when Agent 2 returns no companies.

Sending is always a separate step, by one of three routes:

| Route | How approval works | Audit log |
|---|---|---|
| `python demo_full_pipeline.py` | review package, then an approval checkpoint per draft (`approval.py`) | `approval_audit_log.jsonl` |
| `python send_outreach.py result.json --company <id>` / `--all` | you choose the drafts on the command line | none |
| `orchestrator.run_outreach(result, dry_run=False, approve=..., app_password=...)` | the `approve(contact, subject, body) -> bool` callback; default `console_approval` prompts on stdin | none |

`send_outreach.py` sends the exact text that was drafted, with no regeneration and no new API
call. It refuses to run without `SILAH_SMTP_SENDER_EMAIL` and a real
`SILAH_SMTP_APP_PASSWORD`, rather than falling into simulation mode. It also exits with a
plain message, not a traceback, when the result file is missing, is not valid JSON, or is not
a pipeline result object.

The approval checkpoint, the content check on drafts (`approval.evaluate_draft`) and the review
package are described in [README.md](architecture.md#review-approval-and-sending).

## Sending: `send_actual_email`

`send_actual_email(sender_email, sender_password, to_email, subject, body) -> bool`

- **Server.** Picked from the sender's domain (Gmail, Outlook/Hotmail/Live/MSN, Yahoo,
  iCloud), port 587 with STARTTLS; `SILAH_SMTP_HOST` / `SILAH_SMTP_PORT` override it; an
  unknown domain falls back to Gmail's server. The connection has a 30-second timeout, and a
  failing `quit()` after a successful send does not turn it into a failure.
- **Simulation mode.** With no password, or the literal `DUMMY_PASSWORD`, nothing is sent: it
  prints `Simulation Mode: Email was NOT actually sent…` and returns `True`
  (`test_simulation_mode_is_unchanged_without_a_password`). That return value is why
  `send_outreach.py` refuses to run without real credentials, and why `run_outreach_agent`
  checks the password itself before asking for approval
  (`test_send_without_an_app_password_keeps_the_draft_and_never_reports_sent`).

### SMTP errors

Each failure returns `False` and prints a specific message, because each needs a different fix
(tested in `test_error_handling.py`):

| Failure | Message |
|---|---|
| Login refused (`SMTPAuthenticationError`) | `SMTP rejected the login for <sender>` + `Use a 16-character app password, not the account password.` |
| Recipient refused (`SMTPRecipientsRefused`) | `SMTP refused the recipient <address>` |
| Sender refused (`SMTPSenderRefused`) | `SMTP refused the sender <sender>` |
| Connection failure / timeout / DNS | `Could not reach <host>:<port> (<ErrorType>)` + `Check the network, or SILAH_SMTP_HOST if you set it.` |
| Any other `SMTPException` | `Failed to send email via SMTP (<ErrorType>)` |

When a send fails through `send_outreach.py`, it adds a short diagnosis: whether the password
is 16 characters, and a note that Microsoft is turning off basic SMTP authentication for
personal Outlook/Hotmail accounts.

In the approval checkpoint, a send that returns `False` or raises is logged as
`execution_failed`, never as `executed`.

## Files

| File | Responsibility |
|---|---|
| `outreach_agent.py` | `ContactResearch` / `OutreachResult`, the prompt and model chain, `run_outreach_agent`, `console_approval`, `send_actual_email`, SMTP server selection |
| `send_outreach.py` | CLI that sends saved drafts; `credentials()` and `load_drafts()` |
| `orchestrator.py` | `adapt_agent2_company`, `contact_email`, `run_outreach` |
| `approval.py` | Approval checkpoint, content check, audit log (used by `demo_full_pipeline.py`) |
| `test_outreach.py` | Live manual check on two hand-written contacts (real API calls, dry run only) |
| `test_orchestrator.py`, `test_error_handling.py`, `test_approval.py` | Offline tests for the behaviour above |

## Usage

```python
from outreach_agent import ContactResearch, run_outreach_agent

record = run_outreach_agent(
    ContactResearch(company_id="SA-001", company_name="Example Co",
                    company_email="info@example.com", research_status="found_in_dataset"),
    "Cybersecurity Awareness Platform",
    "Aseel Alsaad", "Example Company", "aseel@example.com", "+966500000000",
)
print(record.outreach_status)   # "DRAFT": written, not sent
```

## Testing

```bash
pytest test_orchestrator.py test_error_handling.py test_approval.py -q   # offline, no key
python test_outreach.py                                                   # live, drafts only
```

## Scope

Agent 3 writes emails and, only when explicitly asked, sends them. It does not score or rank
companies (Agent 2), and it does not research missing contacts: a company with no address is
returned as `REVIEW` for a human to find one.
