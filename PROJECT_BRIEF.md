# SILAH — Project Brief for a Presentation

**How to use this document.** This is source material for building a presentation, not the
presentation itself. It contains the story, the architecture, the engineering decisions with
their evidence, and the numbers. A slide deck built from this should pick a through-line and
cut hard; there is far more here than fits in a talk. The strongest material is in sections 4
and 5 (the four bugs and what they taught us) — that is where the real engineering story is.

**Audience assumed:** technically literate peers, reviewers, or judges. They can read a
formula and will be unimpressed by "we used AI." They will be impressed by measured decisions,
honest failures, and a system that refuses to do something stupid.

---

## 1. What SILAH is, in one paragraph

SILAH is a three-agent system that turns a product description into reviewed, personalized
B2B outreach emails. You describe what you sell. It works out which industries buy it, ranks
500 Saudi companies by how well they fit, and drafts a tailored email to the best matches.
It never sends anything on its own. The name is Arabic for "connection."

**One-line pitch options:**
- "From product description to a reviewed outreach email, with every judgment call on the record."
- "Three agents, 500 companies, 21 API calls, and a shortlist you can actually defend."

---

## 2. The problem

Outbound B2B sales has a targeting problem, not a writing problem. Anyone can generate a
thousand emails. The hard question is *which thousand companies*, and the honest answer for
most tools is "the biggest ones we could find." That produces a shortlist dominated by banks
and telcos regardless of what you sell, because size correlates with visibility, not with fit.

A salesperson doing this manually has to: understand the product well enough to say who buys
it, filter a company list by geography, judge each company's relevance from its description,
rank them, then write something personal to each. That last step is the only one LLMs are
obviously good at. SILAH's argument is that the first four matter more, and that they need
deterministic, inspectable logic rather than a model's vibes.

---

## 3. Architecture

Three agents in sequence, connected by an orchestration layer. No agent imports another;
each runs standalone.

```
User input: product name + description, sender details, city, how many companies
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│ AGENT 1 — Prospect Discovery            product_agent.py        │
│ One LLM call. Reads the product, returns target industries      │
│ (constrained to a fixed 47-name taxonomy) and a buyer profile.  │
│ If the description is too vague, it refuses to guess and asks.  │
└─────────────────────────────────────────────────────────────────┘
        │  orchestrator.adapt_agent1_output  ← the ONLY schema translation
        ▼
┌─────────────────────────────────────────────────────────────────┐
│ AGENT 2 — Qualification & Prioritization  scoring.py            │
│ 500 companies → top 5. Two hard gates, a cost cap, then         │
│ LLM scoring of the survivors only. Full audit trail per         │
│ company, including the ones it rejected and why.                │
└─────────────────────────────────────────────────────────────────┘
        │  orchestrator.adapt_agent2_company
        ▼
┌─────────────────────────────────────────────────────────────────┐
│ AGENT 3 — Outreach                       outreach_agent.py      │
│ One personalized email per shortlisted company, signed with     │
│ the sender's details. DRAFTS ONLY. Sending is a separate,       │
│ deliberate command.                                             │
└─────────────────────────────────────────────────────────────────┘
        │
        ▼
   Human reviews drafts → send_outreach.py delivers the approved text
```

### Agent 2's scoring, the core of the system

```
fit_score = 0.30 × industry_score      (rule-based, deterministic)
          + 0.30 × revenue_score       (rule-based, deterministic)
          + 0.40 × description_score   (LLM judgment)
```

Two of the three terms are pure lookup tables and string matching. No model is involved and
the same input always gives the same output. Only the description term — the genuinely
subjective "would this company care about this product?" — goes to an LLM.

**The funnel**, run on the full 500-company dataset:

| Step | What it does | Type |
|---|---|---|
| 1 | Location match, case-insensitive | Hard gate |
| 2 | Industry match: exact, adjacent, or fuzzy | Hard gate |
| 3 | Cap to the top 20 by industry score, then a revenue + description blend | Cost guard |
| Stage 2 | One LLM call each for the survivors → description score → fit score | Judgment |

---

## 4. The four bugs that shaped the system

**This is the best material in the deck.** Each one is a case where the obvious implementation
produced confidently wrong output, and the fix came from measuring rather than guessing.

### Bug 1: The embeddings were measuring nothing

The first design embedded the product description and compared it to each company's
description by cosine similarity. It returned near-zero for every company regardless of fit.

The cause: `all-MiniLM-L6-v2` is a *sentence-similarity* model. It scores whether two texts
are **about the same thing**. A product description ("a platform that trains employees on
phishing awareness") and a company description ("a Saudi bank offering retail and corporate
services") are never about the same thing, so the honest answer is always ~0. Worse, the few
non-zero scores came from stray word overlap: searching for a water bottle surfaced a
desalination utility because both mention "water."

The fix: stop comparing product to company. Have the LLM write a one-sentence **buyer
profile** in the register a company uses to describe *itself*, then compare that to the
company descriptions. Same model, same maths, same data.

| Query text | Supermarket | Telco | Bank |
|---|---|---|---|
| Raw product ("a stainless steel water bottle") | 0.018 | 0.006 | 0.028 |
| LLM buyer profile | **0.610** | 0.36 | 0.30 |

The tool that proved this, `diagnose_embeddings.py`, is still in the repo and re-runnable. It
deliberately uses the real code path with no test fakes.

**Slide takeaway:** the embedding pipeline was never broken. The question being asked of it was.

### Bug 2: Broad industry lists silently disabled the filter

Agent 1 returned **19 of the 47** industries for a cybersecurity training product — technically
defensible, since banks and hospitals do buy security training. Pinning that list to Agent 2's
industry gate let **480 of 500** companies through. With the gate effectively disabled, ranking
fell back to revenue, and the shortlist became the five largest banks in Saudi Arabia, every
one scoring a perfect 1.00.

The system looked like it was working. The scores looked great. The answer was useless.

The fix: the orchestrator deliberately **discards** Agent 1's industry list and lets Agent 2
run its own inference on the raw product text. Same prompt style, tighter output: 4 industries
instead of 19.

| | Agent 1's list pinned | Agent 2 infers its own |
|---|---|---|
| Industries | 19 | 4 |
| Past the industry gate | 206 | 92 |
| Shortlist | 5 banks, all fit 1.00 | 5 IT companies, fit 0.89–0.94 |

**Slide takeaway:** a filter that passes 96% of its input is not a filter. Uniform top scores
are a symptom, not a success.

### Bug 3: The revenue gate excluded the best matches

Revenue was a hard gate: companies below 100M SAR were cut before scoring. Running the
cybersecurity case revealed that **Cyberani** and **Sirar by stc** — the two purest
cybersecurity firms in the dataset, exact industry match, the highest description similarity
of any company — were both being thrown out for being small. Meanwhile large generalist IT
firms with weaker relevance sailed through.

The whole point of the system is finding the best *fit*, not the biggest company. A hard
revenue gate contradicts that.

The fix: revenue became a weighted score rather than a gate. A low tier still costs a company
points, at most 0.21 of the final score, but a strong industry and description match can
outweigh it. Location and industry remain hard gates, because being in the wrong city or the
wrong industry is genuinely disqualifying in a way that being small is not.

**Slide takeaway:** know which of your filters are real constraints and which are proxies. A
proxy belongs in the score, not the gate.

### Bug 4: Vague input produced confident nonsense

Given "a subscription service for busy people," the system inferred zero industries, skipped
the industry gate because the list was empty, and returned the twenty largest companies by
revenue — with a top fit score of 0.46, above the threshold for human review.

The fix: distinguish "the model answered and said nothing fits" from "the model call failed."
The first now stops the pipeline and asks the user a clarifying question. The second degrades
and continues, because an API outage should not be treated as a product insight. Both are
tagged distinctly in the logs (`llm_empty` versus `llm_failed`).

**Slide takeaway:** the most dangerous failure is the one that produces plausible output.
Build systems that can say "I don't know."

---

## 5. Engineering decisions worth presenting

### Cost control by construction
Scoring 500 companies with an LLM would be 500 API calls per run. SILAH spends **at most 21**:
one to infer the target industries and buyer profile, and at most 20 for the shortlist. The
local gates and the embedding tiebreak do the elimination for free. A full three-agent run,
including drafting five emails, is about **27 calls**. This is a cap by design, not an average.

### Deterministic where it can be, probabilistic where it must be
60% of the fit score comes from lookup tables and string matching that produce identical
output every run. That is what makes the scores defensible: you can point at exactly why a
company scored what it did. The industry matcher handles exact matches, a curated adjacency
graph, aliases ("IT" → "Information Technology"), token overlap, two-hop relationships, and
typo tolerance — all with no model involved.

### Nothing is silently dropped
Every one of the 500 companies gets a log entry, including the 480 that were rejected, tagged
with which gate cut it and why. The audit trail is written to JSONL on every run. You can
always answer "why wasn't company X in my shortlist?"

### Prompt injection is treated as a real threat
Company descriptions come from a dataset, which means they are untrusted input being fed into
prompts. Defenses: a sanitizer that strips instruction-override patterns, chat special tokens
and role markers; untrusted text fenced in the prompt with the model told it is data; the
industry classification constrained by a JSON schema *enum*, so the API itself cannot return
an invented category; and scores clamped to 0–1 on our side, so a manipulated response cannot
push a company above a legitimate one.

### The human is in the loop by architecture, not by policy
Agent 3 drafts. It cannot send. Sending requires a separate command, a separate credential,
and passes through an approval step. This is enforced in code and covered by a test asserting
that a pipeline run always calls Agent 3 in dry-run mode with no approval callback attached.

### One shared rate limiter
All three agents call the same API with the same key, so they share one budget: no more than
N requests in any 60-second window, default 60. Every call site also retries with exponential
backoff, but never retries a missing API key, because that fails identically every time.

---

## 6. The live demo

All three agents, run end to end against the real API and the real 500-company dataset. Every
company named below is genuinely in the data.

**Product:** a B2B platform that trains employees on cybersecurity awareness, phishing risks
and security best practices. **Target city:** Riyadh.

**The funnel:** 500 companies loaded → 213 in Riyadh → 92 with an industry match → 20 scored
by the LLM. Agent 2 inferred four target industries on its own: Cybersecurity, Information
Technology, Software, Technology.

**The shortlist:**

| Rank | Company | Fit | Contact |
|---|---|---|---|
| 1 | solutions by stc | 0.98 | flagged for research |
| 2 | Elm Company | 0.96 | flagged for research |
| 3 | Smart Holdings 39 | 0.96 | flagged for research |
| 4 | Ejada Systems | 0.92 | on file |
| 5 | MIS | 0.92 | on file |

Five IT and technology services companies. No banks, no telcos, nothing that got there on
size alone.

**The point to make from the scored 20.** Of the twenty companies that reached LLM scoring,
**five are in the lowest revenue tier** — every one of which the old hard revenue gate would
have discarded before the model read a word of their description. Two of those five are the
purest cybersecurity firms in the dataset:

| Company | Industry | Revenue tier | Description score | Fit |
|---|---|---|---|---|
| Sirar by stc | Cybersecurity | **low** | 0.85 | 0.73 |
| Cyberani | Cybersecurity | **low** | 0.80 | 0.71 |

Their description scores are among the highest in the entire set, beaten only by the
top-ranked companies. They are small, so they do not win outright, and that is correct: the
system weighs relevance against reach rather than picking one and ignoring the other. What
changed is that they are now *in the conversation* instead of being invisible.

**Agent 3's output:** two emails drafted, three companies flagged for contact research because
no address was on file. Nothing was sent. The three without addresses were correctly *not*
mailed the placeholder text Agent 2 writes into that field, which is a specific trap the
adapter between the two agents exists to catch.

**This is the demo to show live if there is time.** The whole run is a single command, and the
three-cybersecurity-firms detail lands the fit-versus-size argument on one screen.

---

## 7. The numbers

| | |
|---|---|
| Companies in the dataset | 500 (Riyadh 213, Jeddah 152, Dammam 135) |
| Industry taxonomy | 47 categories, shared by all three agents |
| Companies with an email on file | 278 of 500 |
| Fit score formula | 0.30 industry + 0.30 revenue + 0.40 description |
| API calls per full run | ~27, capped at 21 for scoring regardless of dataset size |
| Automated tests | 156, all offline, no API key required |
| Python modules | 15 production, 6 test |
| Lines of Python | ~7,500 |
| Models | `gpt-5.6-luna` for judgment, `all-MiniLM-L6-v2` locally for embeddings |

---

## 8. Suggested narrative arc for the deck

The temptation is to structure it as "here are our three agents." Resist that — it is the
least interesting framing and every team does it. Better:

1. **The trap.** Show a shortlist of five banks for a cybersecurity product, all scoring 1.00.
   Ask the room what's wrong. The scores look perfect. *(This is Bug 2.)*
2. **Why it happened.** The filter was passing 96% of its input, so ranking fell through to
   company size. Reveal that "biggest company" is what most outbound tooling actually optimizes.
3. **What we built instead.** The architecture, the funnel, the split between deterministic
   and probabilistic scoring.
4. **Three more times we were wrong.** The embeddings measuring nothing, the revenue gate
   excluding the best matches, the vague input producing confident nonsense. Each with its
   before/after number.
5. **The demo.** The live run: five IT companies, no banks, and three cybersecurity
   specialists back in the scored set that the old revenue gate would have thrown out.
6. **What makes it trustworthy.** 21-call cost ceiling, full audit trail, injection defenses,
   drafts-never-sends, 156 tests.
7. **Close on the thesis.** Anyone can generate emails. The value is in being able to defend
   the list you generated them for.

**Tone note:** the strongest thing about this project is that every significant design decision
came from running the thing and looking at real output, then changing the code when the output
was bad. Lead with the failures. They are more convincing than the successes, and they are
what separates this from a wrapper around an API call.

---

## 9. Honest limitations, if asked

Worth having answers ready rather than being caught out:

- **The dataset is a fixed CSV of 500 companies.** There is no live company discovery or
  enrichment; the system ranks what it is given.
- **The adjacency graph is hand-curated.** It works well for this taxonomy but would need
  extending for a new market or a much larger industry list.
- **Agent 3 writes cautious, generic-sounding emails.** It follows a strict "no evidence, no
  claim" rule, which keeps it honest but limits how specific it can be with only a one-line
  company description to work from.
- **No CRM integration, no reply handling, no follow-up sequencing.** The pipeline ends at a
  delivered first email.
- **Sending is Gmail-oriented.** SMTP host selection covers the major providers, but personal
  Outlook accounts are effectively blocked by Microsoft disabling basic authentication.
