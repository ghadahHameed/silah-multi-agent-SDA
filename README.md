# SILAH — Agent 1 → Agent 2 → Agent 3 pipeline

This branch holds all three agents' code side by side plus the orchestration layer that
connects them. Each agent is documented in its own file:

- [README_agent1.md](README_agent1.md) — Agent 1, Prospect Discovery (`product_agent.py`)
- [README_agent2.md](README_agent2.md) — Agent 2, Qualification & Prioritization (`qualification_agent.py`, `scoring.py`)
- [README_agent3.md](README_agent3.md) — Agent 3, Outreach (`outreach_agent.py`, `send_outreach.py`)

`DataBsase.py` (Agent 1's Supabase persistence helpers) is here too. Nothing in the pipeline
imports it and it needs its own `SUPABASE_URL` / `SUPABASE_KEY`, so it is optional.

## Pipeline

```
user input (product + sender + search preferences)
        ↓
Agent 1  product_agent.analyze_product         -> Agent1Output
        ↓  orchestrator.adapt_agent1_output    (the ONLY place Agent 1's schema is reshaped)
Agent 2  qualification_agent.qualify_prospects -> ranked companies
        ↓  orchestrator.assemble_result        (adds sender_info + product back in)
        ↓  orchestrator.adapt_agent2_company   (the ONLY place Agent 2's schema is reshaped)
Agent 3  outreach_agent.run_outreach_agent     -> one drafted email per company
```

Entry point: `orchestrator.run_pipeline(...)` takes exactly Agent 1's inputs and runs all
three agents, returning the combined result (`companies` from Agent 2, `outreach` from Agent
3, plus `sender_info` and `product`). Pass `outreach=False` to stop after Agent 2.
`python demo_pipeline_run.py` runs the sample cyber-training product end to end and prints
the funnel, the shortlist, the drafts and the pass-through checks.
`python demo_full_pipeline.py` is the interactive version that goes on to review and send
(see *Review, approval and sending* below, and `HOW_TO_RUN_DEMO.md`).

## Orchestration rules

1. **Agent 2 infers its own target industries.** `adapt_agent1_output` deliberately does not
   forward Agent 1's `icp_industries`. Agent 2's Step 0 (`scoring._resolve_icp` →
   `_infer_icp_strict`) runs on the raw product description exactly as it does when Agent 2 is
   used alone. Agent 1's list is still kept on the result under `agent1_output` for anyone who
   needs it; it just never reaches Agent 2's industry gate. (With Agent 1's broader list pinned
   the gate passed ~480/500 companies and the shortlist became the largest banks by revenue.)
2. **Clarification short-circuit.** If Agent 1 returns `status == "needs_clarification"` the
   pipeline stops there: the result carries Agent 1's `clarification_question` and
   `qualify_prospects` is never called. Agent 2 runs only when Agent 1's status is `"ready"`.
   Agent 2's own `needs_clarification` is surfaced the same way (`stopped_at == "agent2"`).
   In both cases, and when Agent 2 returns no companies, Agent 3 is never called.
3. **`sender_info` is an opaque pass-through as far as Agent 2 is concerned.** It has no home
   in Agent 2's parameters and is not forced into one: the orchestrator copies it from Agent 1's
   output straight onto the final result, untouched — including on a run that stops early.
   Agent 3 then uses it to sign the emails.
4. **Agent 3 drafts, it does not send.** `run_pipeline` always calls it with `dry_run=True`, so
   a pipeline run produces reviewable drafts (`outreach_status: "DRAFT"`) and never touches SMTP
   or stdin. Sending is a deliberate second step — see *Review, approval and sending* below.
   The lowest-level one is `orchestrator.run_outreach(result, dry_run=False, approve=...,
   app_password=...)`, which goes through Agent 3's approval callback (defaulting to a stdin
   prompt) before `smtplib` is involved at all.

Field mapping (`adapt_agent1_output`):

| Agent 1 (`Agent1Output`)                      | Agent 2 (`qualify_prospects`) |
|-----------------------------------------------|-------------------------------|
| *(not in the output; the raw input text)*     | `icp_description`             |
| `search_preferences.preferred_city`           | `target_location`             |
| `search_preferences.requested_company_count`  | `top_n`, clamped to 1–5       |
| `buyer_profile`                               | `buyer_profile` (as-is)       |
| `icp_industries`                              | **not passed** (rule 1)       |
| `sender_info`, `status`, `clarification_question` | not passed (carried by the orchestrator) |

Field mapping (`adapt_agent2_company`):

| Agent 2 (`companies` entry)   | Agent 3 (`ContactResearch`) |
|-------------------------------|------------------------------|
| `company_id`                  | `company_id`                 |
| `company_name`                | `company_name`               |
| `email`                       | `company_email`, **but only if it is a real address** |
| *(derived)*                   | `research_status`            |
| `reason`                      | `fit_reason`                 |
| *(dataset row, by `company_id`)* | `industry`, `business_description`, `website` |
| `fit_score`, `match_level`    | not passed (an email never talks about scores) |

That `email` caveat matters: when a company has no address on file, Agent 2 puts a
human-review sentence in the field rather than leaving it blank. `orchestrator.contact_email`
checks the shape of the value, so Agent 3 receives `None` and flags the company for review
instead of trying to mail a sentence.

## Configuration

One `.env` in the project root, read by all three agents (see `.env.example`):

```
SILAH_OPENAI_API_KEY=sk-...      # required by all three agents
OPENAI_MODEL=gpt-5.6-luna        # Agents 1 and 3 read this; Agent 2 uses scoring_config.OPENAI_MODEL (same value)
# OPENAI_BASE_URL=               # optional custom endpoint (the OpenAI SDK's own variable name)
# SUPABASE_URL= / SUPABASE_KEY=  # only for DataBsase.py, not used by the pipeline
```

`OPENAI_MODEL` here must match `scoring_config.OPENAI_MODEL`; the orchestrator logs a warning
at import if they differ.

Optional variables (the last two rows are not in `.env.example` yet):

| Variable | Used by | Effect |
|---|---|---|
| `SILAH_MAX_REQUESTS_PER_MINUTE` | `ratelimit.py` | Shared request budget (see *Rate limiting*) |
| `SILAH_SMTP_SENDER_EMAIL`, `SILAH_SMTP_APP_PASSWORD` | `send_outreach.py`, `demo_full_pipeline.py` | Sending account; only needed to send |
| `DEMO_RECIPIENT_EMAIL_OVERRIDE` | `demo_full_pipeline.py` | Where approved demo mail goes (default: the sending account) |
| `SILAH_SMTP_HOST`, `SILAH_SMTP_PORT` | `outreach_agent.send_actual_email` | Override the SMTP server picked from the sender's domain |
| `SILAH_REVIEW_REASON_STYLE` | `review_package.py` | `template` skips the LLM rewrite of `selection_reason` |

## Rate limiting

All three agents call the same API with the same key, so they share one budget:
`ratelimit.LIMITER`, a single instance imported by each (`test_ratelimit.py` asserts all three
agents hold the same object). The rule is one sentence long, which is the point: **no more
than N requests in any 60-second window**, where N is `SILAH_MAX_REQUESTS_PER_MINUTE`
(default 60). A call takes a slot if the window has room, otherwise it sleeps exactly until
the oldest call ages out. An unset value uses the default, a non-numeric one falls back to
the default with a logged warning, `0` disables waiting, and a negative value is treated as `0`.

A full pipeline run makes about 22 calls, comfortably under the default, so in practice
nothing waits. The review package adds at most one call per shortlisted company (≤ 5), through
the same limiter. Throttling only starts on a run big enough to actually risk a 429.

Rate limiting does not replace retry, it complements it. The limiter stops *us* sending too
fast; the `tenacity` retry on each call site handles the 429 that still arrives when something
else is sharing the key. Every agent call site has both, with the same policy: three attempts,
exponential backoff with jitter, and no retry on a missing key, which would fail identically
every time. The one exception is the review package's `selection_reason` rewrite, which is
rate-limited but deliberately not retried: it is cosmetic, and on any failure it falls back
to a template immediately.

The test suite disables the limiter in `conftest.py`, so it never sleeps.

## Run

```bash
pip install -r requirements.txt
pytest test_agent2_scoring.py test_approval.py test_error_handling.py \
       test_orchestrator.py test_ratelimit.py test_review_package.py -q   # 207 tests, offline, no key
python demo_pipeline_run.py                              # live end-to-end (~27 API calls)
python demo_full_pipeline.py                             # live, interactive: review, approve, really send
python test_agent.py                                     # Agent 1's own live checks
python demo_agent2_run.py                                # Agent 2 alone, interactive
python test_outreach.py                                  # Agent 3's own live checks (drafts only)
```

## Error handling

Covered by `test_error_handling.py`:

- **Prospect CSV.** A missing file, a directory in its place, a non-UTF-8 file or an unparseable
  CSV raises `prospect_loader.ProspectDataError` naming the path and the cause, never a raw
  `FileNotFoundError` / `UnicodeDecodeError`. A few bad rows (no `company_id` / `company_name`,
  non-numeric revenue) are skipped or defaulted with a warning, not fatal.
- **Agent 1** drops any industry the model returns that is outside its own taxonomy (logged).
- **Agent 3** turns one failed draft into a `REVIEW` record instead of failing the batch, and
  `orchestrator.run_outreach` catches anything Agent 3 could not, so the other companies still
  get drafted.
- **Sending** gives a specific message per SMTP failure — see
  [README_agent3.md](README_agent3.md#smtp-errors).

## Review, approval and sending

A pipeline run never sends (rule 4; `test_pipeline_never_sends_and_never_prompts`). There are
three ways to send afterwards, and only the interactive demo uses the review package, the
approval checkpoint and the audit log described below:

| Path | Approval | Audit log |
|---|---|---|
| `python demo_full_pipeline.py` | review package, then `approval.create_approval_checkpoint` / `resume_after_approval` per draft | `approval_audit_log.jsonl` |
| `python send_outreach.py result.json ...` | you pick drafts on the command line | none |
| `orchestrator.run_outreach(result, dry_run=False, ...)` | Agent 3's `approve` callback | none |

**Review package** (`review_package.py`, `test_review_package.py`). Before the first approval
prompt, the demo prints every shortlisted company (1–5) as one block, ordered by `fit_score`
descending, and writes it to `review_package.md` and `review_package.json` (both gitignored).
Each record carries the company, match level, fit score, contact, `selection_reason` and the
draft. A company with no address gets `"No contact information available — manual research
required"` as its contact, and in place of the draft a note that scales with `match_level`
(*high-fit* / *moderate-fit* / *low-fit*). `selection_reason` is Agent 2's `reason` rewritten
as formal prose by one short LLM call; if that call fails, or just echoes its input, a
deterministic template is used instead, so the field is never empty and never the raw reason.

**Approval checkpoint and audit trail** (`approval.py`, `test_approval.py`). Each draft becomes
a checkpoint in `awaiting_approval`; `resume_after_approval` is the only code that reaches the
send call, and only on approval. A rejected checkpoint never sends, and a checkpoint that has
already been decided cannot be re-approved or re-sent (the attempt is logged as
`duplicate_resume_ignored`). The final `status` is `executed` only when the send reported
delivery; a send that returns `False` or raises ends as `execution_failed`. Each finished
checkpoint — reviewer, timestamps, content check, outcome — is appended as one line to
`approval_audit_log.jsonl` (gitignored).

**Content check.** `approval.evaluate_draft` flags prior-contact or already-sent language
(*"as discussed"*, *"has been sent"*, …), a draft that does not name the sender, and a body
under 50 characters. It is advisory: `format_content_warning` prints the issues above the
draft and the reviewer still decides.

### Sending a draft with `send_outreach.py`

To mail a draft after reading it, save the run's result to JSON
and use `send_outreach.py`, which sends the exact text that was drafted (no regeneration, no
new API call):

```bash
python send_outreach.py result.json                      # list the drafts
python send_outreach.py result.json --company SA-001     # send one
python send_outreach.py result.json --all                # send every draft
```

It needs `SILAH_SMTP_SENDER_EMAIL` and `SILAH_SMTP_APP_PASSWORD` in `.env` and **refuses to
run without them**. That refusal is deliberate: `outreach_agent.send_actual_email` falls back
to a simulation mode that reports success without sending, which is fine for its own manual
test but would be misleading here. SMTP failures (refused login, refused recipient, unreachable
server) are reported by name; see [README_agent3.md](README_agent3.md#smtp-errors).
