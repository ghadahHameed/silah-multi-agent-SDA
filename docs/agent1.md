# Agent 1 — Prospect Discovery Agent

Agent 1 is the first stage of the SILAH multi-agent workflow.

It collects the user's product information, sender information, and optional search preferences, then converts the product description into a structured prospect profile for Agent 2.

Agent 1 does **not** search, score, or rank companies.

## Pipeline position

```text
User Input
    ↓
Agent 1: Prospect Discovery   ← this component
    ↓
ICP Industries + Buyer Profile
+ Sender Info + Search Preferences
    ↓
Agent 2: Qualification & Prioritization
    ↓
Agent 3: Outreach & Next Action
```

## Input

Agent 1 receives:

- `product_name`
- `product_description`
- `sender_name`
- `sender_company_name`
- `sender_email`
- `sender_phone`
- `preferred_city` — optional
- `requested_company_count` — optional, default 5

Only the product name and description are analyzed by the LLM.

Sender information and search preferences are passed through unchanged.

## Prospect understanding

Agent 1 uses one LLM call per run to generate:

- `icp_industries`
- `buyer_profile`

The call is rate-limited through the shared `ratelimit.LIMITER` and retried with `tenacity` (three attempts, exponential backoff with jitter). A missing `SILAH_OPENAI_API_KEY` is raised as a `RuntimeError` and not retried; any other failure after the retries is raised as `ProductAnalysisError` rather than a raw API error.

### ICP industries

The industries are selected only from the fixed taxonomy used by the SILAH company dataset (`ALLOWED_INDUSTRIES` in `product_agent.py`).

This prevents the model from generating industry labels that do not exist in the dataset. The prompt asks for taxonomy names only, and the result is then filtered by `_known_industries_only`: any name outside the taxonomy is dropped with a logged warning, matching is case-insensitive (`"cybersecurity"` is kept as `"Cybersecurity"`), and duplicates are removed.

Example:

```json
"icp_industries": [
  "Cybersecurity",
  "Information Technology",
  "Software"
]
```

### Buyer profile

The buyer profile describes the type of company most likely to benefit from the product.

Example:

```text
Organizations that operate digital systems and need recurring
employee cybersecurity awareness and phishing-prevention training.
```

Agent 2 uses this profile when comparing the product need with company descriptions.

## Clarification

If the product description is too vague to identify suitable industries, Agent 1 does not guess.

The status is decided after the taxonomy filter: if no valid industry is left — including when every industry the model returned was outside the taxonomy — the result is `needs_clarification`. The model's own question is used when it gives one; otherwise the default question below.

It returns:

```json
{
  "status": "needs_clarification",
  "icp_industries": [],
  "buyer_profile": "",
  "clarification_question": "What business problem does this product solve?"
}
```

## Output

Example successful output:

```json
{
  "status": "ready",
  "icp_industries": [
    "Cybersecurity",
    "Information Technology"
  ],
  "buyer_profile": "Organizations that operate digital systems and need employee cybersecurity training.",
  "sender_info": {
    "name": "Aseel Alsaad",
    "company_name": "Example Company",
    "email": "aseel@example.com",
    "phone": "+966500000000"
  },
  "search_preferences": {
    "preferred_city": "Riyadh",
    "requested_company_count": 5
  },
  "clarification_question": null
}
```

## Handoff to Agent 2

Agent 1 produces:

- `icp_industries`
- `buyer_profile`
- `sender_info`
- `search_preferences`

In the full pipeline, `orchestrator.adapt_agent1_output` decides what actually reaches Agent 2 (see [README.md](architecture.md#orchestration-rules)):

- `buyer_profile` is passed as-is.
- `search_preferences.preferred_city` becomes Agent 2's `target_location`, and `requested_company_count` becomes `top_n`, clamped to 1–5.
- `icp_industries` is **not** passed. Agent 2 infers its own target industries from the raw product description; Agent 1's list stays on the pipeline result under `agent1_output` (`test_industry_gate_uses_agent2_inference_not_agent1_list`).
- `sender_info` is not given to Agent 2; the orchestrator carries it untouched to the final result, where Agent 3 uses it to sign the emails.
- If the status is `needs_clarification`, the pipeline stops here and Agent 2 is never called.

Agent 2 then handles company filtering, scoring, and ranking.

## Files

| File | Responsibility |
|---|---|
| `product_agent.py` | Agent 1 logic, models, prompt, taxonomy filter, structured output, and an interactive CLI (`python product_agent.py`) |
| `test_agent.py` | Agent 1's live checks (real API calls; needs the key) |
| `test_error_handling.py` | Offline tests for the taxonomy filter, among others |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Excludes local environment files and API keys |

## Usage

```python
from product_agent import analyze_product

result = analyze_product(
    product_name="Cybersecurity Awareness Platform",
    product_description="A B2B platform that trains employees on cybersecurity awareness and phishing risks.",
    sender_name="Aseel Alsaad",
    sender_company_name="Example Company",
    sender_email="aseel@example.com",
    sender_phone="+966500000000",
    preferred_city="Riyadh",
    requested_company_count=5
)

print(result.model_dump_json(indent=2))
```

## Testing

Run:

```bash
python test_agent.py
```

It runs three products (two clear, one vague) and checks that:

- each gets the expected status (`ready` or `needs_clarification`)
- a `ready` result has non-empty industries and a non-empty buyer profile
- vague descriptions trigger clarification: empty industries and a clarification question
- sender information is present and `requested_company_count` is at least 1

These make real API calls and print PASS/FAIL per case rather than running under pytest.
That industries stay within the dataset taxonomy is checked offline, in `test_error_handling.py`:

```bash
pytest test_error_handling.py -q
```

## Scope

Agent 1 handles:

```text
Product Understanding
→ ICP Industries
→ Buyer Profile
```

Agent 2 handles company qualification and ranking.

Agent 3 drafts the outreach emails; contact addresses come from the dataset via Agent 2.
