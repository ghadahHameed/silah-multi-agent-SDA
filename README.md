# SILAH: Multi-Agent B2B Outreach System

[English](README.md) | [العربية](README.ar.md)

A multi-agent AI system that turns a product description into personalized B2B outreach emails for Saudi companies. It works out which industries buy the product, ranks 500 companies by how well they fit, and drafts an email for each of the best matches. A person reviews every draft, and nothing is sent without their approval.

Built with Python, LangChain, the OpenAI API, Sentence Transformers and Pydantic.

**Project Status:** Functional MVP

*SILAH (صلة) is Arabic for "connection".*

## Problem Statement

Outbound B2B sales is mainly a targeting problem. Writing an email is the easy part. The hard part is deciding which companies to write to. Many tools end up ranking by company size, so the shortlist fills with the biggest banks and telecom companies whatever the product is. Doing it by hand takes a long time: understand who buys the product, filter companies by city, read each company's description, rank them, then write a tailored email to each one.

## Solution

SILAH runs three AI agents one after the other:

- **Agent 1, Prospect Discovery:** reads the product and describes the ideal buyer. If the description is too vague, it asks one clarifying question instead of guessing.
- **Agent 2, Qualification & Prioritization:** filters the 500 companies by city and industry, then scores the remaining ones. Two parts of the score are fixed rules (industry and revenue) and one is an AI judgment (does this company's business need the product?). Every company gets a written reason, including the ones it rejected.
- **Agent 3, Outreach:** writes one tailored email per shortlisted company, based on what the company does and why it fits. It only uses facts from the inputs.
- **Human-in-the-loop:** the emails are drafts. A person reviews them and approves each one before it is sent.

> ⚠️ **Note:** The fit score is an estimate of how well a company matches a product, based on the dataset. It does not predict whether a company will reply or buy.

## How It Works

```mermaid
flowchart TD
    A["Product, sender details, city, number of companies"] --> B["Agent 1: Prospect Discovery<br/>buyer profile, or a clarifying question"]
    B --> C["Agent 2: Qualification & Prioritization<br/>500 companies → city → industry → top 20 → AI scoring"]
    C --> D["Agent 3: Outreach<br/>one tailored draft per company"]
    D --> E{"Human review"}
    E -- Approve --> F["Email sent"]
    E -- Reject --> G["Not sent, decision logged"]
```

Agent 2's fit score:

```
fit_score = 0.30 × industry_score     (rule-based)
          + 0.30 × revenue_score      (rule-based)
          + 0.40 × description_score  (AI judgment)
```

Only the 20 strongest candidates go to the AI scoring step, so a run costs about the same whatever the size of the dataset.

## Example

A real run. The sender details are fictional, and nothing was sent.

**Input:** *CyberAware*: a B2B platform that helps organizations train employees on cybersecurity awareness, phishing risks, and security best practices. City: Riyadh. Companies: 5.

**Agent 2:** chose the *Cybersecurity*, *Information Technology*, *Software* and *Technology* industries, then narrowed the list down:
`500 companies → 213 in Riyadh → 92 in a matching industry → 20 scored → top 5`

| Company | Fit score | Why it was chosen (shortened) | Agent 3 |
|---|---|---|---|
| solutions by stc | 0.94 | An ICT provider focused on cybersecurity and managed services; needs training for its own staff and could offer it to clients | No email on file: flagged for manual research |
| Elm Company | 0.92 | A government and enterprise technology company that handles sensitive systems | No email on file: flagged for manual research |
| Smart Holdings 39 *(synthetic)* | 0.90 | A B2B IT systems provider whose employees handle sensitive systems | No email on file: flagged for manual research |
| Ejada Systems | 0.88 | An IT services company that manages sensitive systems | Draft written |
| MIS | 0.86 | An IT systems integrator whose staff need security awareness | Draft written |

**Agent 3:** this is the draft for Ejada Systems:

> **Subject:** Cybersecurity awareness for Ejada Systems
>
> Dear Ejada Systems team,
>
> As an IT services company delivering digital transformation and technology solutions, Ejada Systems works across environments where employees may handle sensitive systems and information. Maintaining strong security practices therefore depends not only on technology, but also on employee awareness.
>
> CyberAware helps organizations train employees on cybersecurity awareness, phishing risks, and security best practices. It could support Ejada Systems in giving its teams practical guidance for recognizing phishing attempts and following safer day-to-day security practices.
>
> Would a brief 15–20 minute call be useful to explore whether CyberAware is relevant to your employee awareness needs?
>
> Best regards,<br/>
> Ghadah<br/>
> Silah AI<br/>
> ghadah@silah.example<br/>
> +966500000000

Every fact in the email comes from the inputs: the company's description in the dataset (*"IT services company delivering digital transformation and technology solutions"*), and the product description. The three companies without an email address show the human-in-the-loop part of the system: they were flagged for research instead of being skipped silently.

## Key Features

- **Explainable ranking:** every company's score is broken down into its parts, and the full audit trail, including rejected companies and the reason they were cut, is saved to a log file.
- **Asks instead of guessing:** a description that is too vague to say who buys the product returns a clarifying question.
- **Grounded emails:** Agent 3 follows a "No evidence, no claim" rule. No invented numbers, clients or results, and no claims of previous contact.
- **Human approval before sending:** a pipeline run only writes drafts. Each send needs an explicit approval, a draft can't be sent twice, and each decision is logged with the reviewer's name and the time.
- **Automatic draft check:** flags drafts that claim previous contact, leave out the sender's name, contain unfilled placeholders, or are too short.
- **Bounded cost:** AI scoring is capped at 20 companies per run, and all three agents share one rate limit, with automatic retry on temporary API errors.
- **Prompt-injection defenses:** company and product text is marked as untrusted data in the prompts of Agents 2 and 3, and Agent 2 also removes instruction-like phrases before scoring.
- **Safe failures:** one failed company never stops the run. It is flagged for human review and the rest continue.

## Tech Stack

| Part | Technology |
|---|---|
| Language | Python |
| Agents and prompts | LangChain (`langchain-openai`, `langchain-core`) |
| AI: buyer profile, industry inference, scoring, emails | OpenAI API (model `gpt-5.6-luna`) |
| Semantic similarity, runs locally | sentence-transformers (model `all-MiniLM-L6-v2`) |
| Data validation | Pydantic |
| Retry and backoff | tenacity |
| Sending email | smtplib (Gmail, Outlook, Yahoo, iCloud) |
| Optional storage | Supabase (`database.py`, not used by the pipeline) |
| Tests | pytest |

## Requirements

- **Python 3.13** (the version it is developed and tested on)
- **An OpenAI API key**
- **About 2 GB of disk space** for the dependencies (mostly PyTorch) and the local embedding model, which is downloaded automatically the first time
- **To send email (optional):** a Gmail account with a 16-character [App Password](https://myaccount.google.com/apppasswords)

## Installation & Setup

**1. Get the code**

```bash
git clone https://github.com/ghadahHameed/silah-multi-agent-SDA.git
cd silah-multi-agent-SDA
```

**2. Create a virtual environment and install the dependencies**

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

**3. Set up the environment variables:** copy `.env.example` to `.env` and put your key in it (see the next section).

**4. Run the demo**

```bash
python demo_full_pipeline.py
```

> The first run takes longer, because the embedding model is downloaded and loaded the first time.

## Environment Variables

Put them in a `.env` file in the project root. `.env` is listed in `.gitignore`, so it is never uploaded. **Never share your key or commit it.**

| Variable | Required | Description |
|---|---|---|
| `SILAH_OPENAI_API_KEY` | Yes | Your OpenAI API key, used by all three agents |
| `OPENAI_MODEL` | No | The model to use. Default: `gpt-5.6-luna` |
| `SILAH_SMTP_SENDER_EMAIL` | To send | The Gmail account that sends the emails |
| `SILAH_SMTP_APP_PASSWORD` | To send | That account's App Password (not the account password) |
| `DEMO_RECIPIENT_EMAIL_OVERRIDE` | No | Where the demo sends approved emails. Default: the sending account itself |
| `SILAH_MAX_REQUESTS_PER_MINUTE` | No | Shared API budget for the three agents. Default: 60 |

```
SILAH_OPENAI_API_KEY=your-openai-api-key-here
```

> **Windows:** if `SILAH_OPENAI_API_KEY` is also set in Windows' own environment variables, that value is used instead of the one in `.env`.

## How to Use

1. Run `python demo_full_pipeline.py`.
2. Enter your name (recorded with each approval), the product name and description, the sender details, the city (Riyadh, Jeddah or Dammam), and how many companies you want (1–5).
3. Wait about a minute while the three agents run.
4. Read the shortlist and the review package: each company with its score, why it was chosen, and its draft. The package is also saved to `review_package.md`.
5. Approve or reject each draft. In the demo, approved emails go to your own inbox (or `DEMO_RECIPIENT_EMAIL_OVERRIDE`), **never to the companies in the dataset**.

To review drafts and send them separately, see [docs/architecture.md](docs/architecture.md#sending-a-draft-with-send_outreachpy).

## Testing

The project includes **224 automated tests**. All of them run offline, without an API key, and none of them sends email. They cover:

- Agent 2's scoring, filtering, ranking and edge cases.
- The orchestration between the three agents, and the rule that a pipeline run never sends.
- The quality of Agent 3's inputs, and that it never reports an email as sent when it wasn't.
- The approval checkpoint, the audit log and the automatic draft check.
- The review package.
- Error handling: missing or broken data files, API failures, SMTP failures.
- The shared rate limiter.

**Test distribution:**

| File | Tests |
|---|---|
| `test_agent2_scoring.py` | 96 |
| `test_orchestrator.py` | 29 |
| `test_approval.py` | 27 |
| `test_review_package.py` | 24 |
| `test_error_handling.py` | 19 |
| `test_agent3_quality.py` | 17 |
| `test_ratelimit.py` | 12 |
| **Total** | **224** |

### Running the tests

```bash
pytest -q
```

`test_agent.py` and `test_outreach.py` are manual scripts that call the real API (`python test_agent.py`). They are not part of the automated suite.

## Project Structure

```
product_agent.py         # Agent 1: buyer profile and industries
qualification_agent.py   # Agent 2: entry point
scoring.py               # Agent 2: filtering, scoring and ranking
scoring_config.py        # Agent 2: weights, thresholds and model settings
industry_lookup.py       # Agent 2: industry taxonomy and related industries
prospect_loader.py       # loads the company dataset
outreach_agent.py        # Agent 3: drafting emails and sending over SMTP
orchestrator.py          # connects the three agents
approval.py              # approval checkpoint, audit log, draft check
review_package.py        # the review package shown before approval
send_outreach.py         # sends drafts you have already reviewed
ratelimit.py             # rate limit shared by the three agents
database.py              # optional Supabase storage (not used by the pipeline)
demo_full_pipeline.py    # interactive demo: run, review, approve, send
demo_pipeline_run.py     # non-interactive end-to-end run
demo_agent2_run.py       # Agent 2 on its own
diagnose_embeddings.py   # diagnostic for the embedding step
silah_data.csv           # the dataset: 500 companies (constructed, based on ~100 real ones)
test_*.py                # tests
docs/                    # detailed documentation and PDFs
```

## Documentation

- [Architecture and orchestration](docs/architecture.md): how the agents connect, the configuration, rate limiting and error handling
- [Agent 1](docs/agent1.md), [Agent 2](docs/agent2.md), [Agent 3](docs/agent3.md): each agent in detail
- [Running the demo](docs/demo.md)
- [Project brief](docs/project-brief.md): design decisions, the bugs that shaped the system, and the numbers
- [Project overview (PDF)](docs/Silah_Project_Overview.pdf) and [system architecture (PDF)](docs/system_architecture.pdf)

## Known Limitations

- The dataset is a constructed CSV of 500 companies in Riyadh, Jeddah and Dammam. We built about 100 rows from real Saudi companies, and generated the rest based on those 100 rows, to test the system at scale. There is no live company search or data enrichment, and the contact details have not been verified.
- Each company's description is one line, which limits how specific an email can be.
- The industry relationships used for matching are curated by hand for this taxonomy, and would need extending for a new market.
- No CRM integration, reply tracking or follow-up emails. The system stops at the first email.
- Sending works best with Gmail. Microsoft is turning off basic SMTP login for personal Outlook/Hotmail accounts.
- Company and product text is sent to the OpenAI API. Don't use it with confidential data.
