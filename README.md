# SILAH — Agent 1 → Agent 2 → Agent 3 pipeline

This branch holds all three agents' code side by side plus the orchestration layer that
connects them. Each agent is documented in its own file:

- [README_agent1.md](README_agent1.md) — Agent 1, Prospect Discovery (`product_agent.py`)
- [README_agent2.md](README_agent2.md) — Agent 2, Qualification & Prioritization (`qualification_agent.py`, `scoring.py`)
- Agent 3, Outreach (`outreach_agent.py`) has no README of its own yet; its behaviour is described under rule 4 below.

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
3. **`sender_info` is an opaque pass-through as far as Agent 2 is concerned.** It has no home
   in Agent 2's parameters and is not forced into one: the orchestrator copies it from Agent 1's
   output straight onto the final result, untouched. Agent 3 then uses it to sign the emails.
4. **Agent 3 drafts, it does not send.** `run_pipeline` always calls it with `dry_run=True`, so
   a pipeline run produces reviewable drafts (`outreach_status: "DRAFT"`) and never touches SMTP
   or stdin. Sending is a deliberate second step: `orchestrator.run_outreach(result,
   dry_run=False, approve=..., app_password=...)`, which goes through the approval callback
   (defaulting to a stdin prompt) before `smtplib` is involved at all.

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
| `fit_score`, `match_level`, `reason` | not passed (Agent 3 writes from the product and the company) |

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

## Rate limiting

All three agents call the same API with the same key, so they share one budget:
`ratelimit.LIMITER`, a single instance imported by each. The rule is one sentence long, which
is the point: **no more than N requests in any 60-second window**, where N is
`SILAH_MAX_REQUESTS_PER_MINUTE` (default 60). A call takes a slot if the window has room,
otherwise it sleeps exactly until the oldest call ages out.

A full pipeline run makes about 22 calls, comfortably under the default, so in practice
nothing waits. Throttling only starts on a run big enough to actually risk a 429.

Rate limiting does not replace retry, it complements it. The limiter stops *us* sending too
fast; the `tenacity` retry on each call site handles the 429 that still arrives when something
else is sharing the key. Every call site now has both, with the same policy: three attempts,
exponential backoff with jitter, and no retry on a missing key, which would fail identically
every time.

The test suite disables the limiter in `conftest.py`, so it never sleeps.

## Run

```bash
pip install -r requirements.txt
pytest test_orchestrator.py test_agent2_scoring.py -q   # offline, no key needed
python demo_pipeline_run.py                              # live end-to-end (~27 API calls)
python test_agent.py                                     # Agent 1's own live checks
python demo_agent2_run.py                                # Agent 2 alone, interactive
python test_outreach.py                                  # Agent 3's own live checks (drafts only)
```

## Sending a draft

A pipeline run never sends. To mail a draft after reading it, save the run's result to JSON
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
test but would be misleading here.
