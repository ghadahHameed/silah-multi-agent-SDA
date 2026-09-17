# SILAH — Agent 1 → Agent 2 → Agent 3 pipeline

This branch holds both agents' code side by side plus the orchestration layer that
connects them. Each agent is documented in its own file:

- [README_agent1.md](README_agent1.md) — Agent 1, Prospect Discovery (`product_agent.py`)
- [README_agent2.md](README_agent2.md) — Agent 2, Qualification & Prioritization (`qualification_agent.py`, `scoring.py`)

## Pipeline

```
user input (product + sender + search preferences)
        ↓
Agent 1  product_agent.analyze_product        -> Agent1Output
        ↓  orchestrator.adapt_agent1_output   (the ONLY place Agent 1's schema is reshaped)
Agent 2  qualification_agent.qualify_prospects -> ranked companies
        ↓  orchestrator.assemble_result        (adds sender_info + product back in)
Agent 3  handoff dict (companies + product + sender_info)
```

Entry point: `orchestrator.run_pipeline(...)` takes exactly Agent 1's inputs and returns the
Agent 3 handoff. `python demo_pipeline_run.py` runs the sample cyber-training product
end to end and prints the funnel, the shortlist and the pass-through checks.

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
3. **`sender_info` is an opaque pass-through.** It has no home in Agent 2's parameters and is
   not forced into one: the orchestrator copies it from Agent 1's output straight onto the final
   result, untouched, for Agent 3.

Field mapping (`adapt_agent1_output`):

| Agent 1 (`Agent1Output`)                      | Agent 2 (`qualify_prospects`) |
|-----------------------------------------------|-------------------------------|
| *(not in the output; the raw input text)*     | `icp_description`             |
| `search_preferences.preferred_city`           | `target_location`             |
| `search_preferences.requested_company_count`  | `top_n`, clamped to 1–5       |
| `buyer_profile`                               | `buyer_profile` (as-is)       |
| `icp_industries`                              | **not passed** (rule 1)       |
| `sender_info`, `status`, `clarification_question` | not passed (carried by the orchestrator) |

## Configuration

One `.env` in the project root, read by both agents (see `.env.example`):

```
SILAH_OPENAI_API_KEY=sk-...      # required by both agents
OPENAI_MODEL=gpt-5.6-luna        # Agent 1 reads this; Agent 2 uses scoring_config.OPENAI_MODEL (same value)
# OPENAI_BASE_URL=               # optional custom endpoint (the OpenAI SDK's own variable name)
```

`OPENAI_MODEL` here must match `scoring_config.OPENAI_MODEL`; the orchestrator logs a warning
at import if they differ.

## Run

```bash
pip install -r requirements.txt
pytest test_orchestrator.py test_agent2_scoring.py -q   # offline, no key needed
python demo_pipeline_run.py                              # live end-to-end (~22 API calls)
python test_agent.py                                     # Agent 1's own live checks
python demo_agent2_run.py                                # Agent 2 alone, interactive
```
