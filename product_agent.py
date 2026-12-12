import logging
import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from ratelimit import LIMITER


load_dotenv()

logger = logging.getLogger("agent1.product_agent")


ALLOWED_INDUSTRIES = [
    "Agriculture Investment",
    "Airlines",
    "Artificial Intelligence",
    "Aviation Services",
    "Banking",
    "Chemicals",
    "Cloud Communications",
    "Construction",
    "Consumer Goods",
    "Cybersecurity",
    "Data & AI",
    "Delivery Technology",
    "E-commerce Technology",
    "Economic Development",
    "Education",
    "Energy",
    "Entertainment & Tourism",
    "Financial Services",
    "Fintech",
    "Food & Beverage",
    "Food & Retail",
    "Food Delivery",
    "Food Technology",
    "Gaming",
    "Healthcare",
    "Healthcare & Consumer",
    "Healthcare Supply Chain",
    "Hospitality",
    "Information Technology",
    "Insurance",
    "Investment",
    "Logistics",
    "Logistics & Infrastructure",
    "Manufacturing",
    "Mining",
    "Pharmaceuticals",
    "Real Estate",
    "Real Estate & Tourism",
    "Retail",
    "Software",
    "Technology",
    "Telecommunications",
    "Tourism",
    "Tourism & Hospitality",
    "Travel",
    "Travel Technology",
    "Utilities"
]

class ProductAnalysisError(RuntimeError):
    """Agent 1's model call failed after retries. Raised instead of a raw API error."""


DEFAULT_CLARIFICATION_QUESTION = "What business problem does this product solve?"


class SenderInfo(BaseModel):
    name: str
    company_name: str
    email: str
    phone: str


class SearchPreferences(BaseModel):
    preferred_city: str | None = None

    requested_company_count: int = Field(
        default=5,
        ge=1
    )


class ProspectAnalysis(BaseModel):
    icp_industries: list[str] = Field(
        description=(
            "Industries that best match the product. "
            "Must only contain values from the provided taxonomy."
        )
    )

    buyer_profile: str = Field(
        description=(
            "A description of the type of company most likely "
            "to benefit from the product."
        )
    )

    clarification_question: str | None = Field(
        default=None,
        description=(
            "One clarification question if the product description "
            "is too vague to determine target industries."
        )
    )


class Agent1Output(BaseModel):
    status: str
    icp_industries: list[str]
    buyer_profile: str
    sender_info: SenderInfo
    search_preferences: SearchPreferences
    clarification_question: str | None = None


# Shared configuration -- the same variable names Agent 2 reads, so one .env
# serves the whole pipeline (see .env.example):
#   SILAH_OPENAI_API_KEY  required. Project-scoped name, deliberately not the
#                         global OPENAI_API_KEY, so it cannot collide with it.
#   OPENAI_MODEL          optional; defaults to Agent 2's model
#                         (scoring_config.OPENAI_MODEL) so both agents agree.
#   OPENAI_BASE_URL       optional custom endpoint (the OpenAI SDK's own name;
#                         Agent 2's client honours it implicitly).
DEFAULT_OPENAI_MODEL = "gpt-5.6-luna"

_model_cache: dict = {}


def _get_model():
    """Build the structured-output model once, on first use.

    Built lazily rather than at import so this module (and anything that
    imports it, such as the orchestrator's offline tests) loads without
    credentials; the key is only needed when analyze_product actually runs.
    """
    if "model" not in _model_cache:
        api_key = os.getenv("SILAH_OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "SILAH_OPENAI_API_KEY is not set; Agent 1 cannot call the model. "
                "Export it or add it to .env in the project root."
            )
        _model_cache["model"] = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "").strip() or DEFAULT_OPENAI_MODEL,
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            temperature=0
        ).with_structured_output(ProspectAnalysis)
    return _model_cache["model"]


# Retry policy matched to Agent 2's: three attempts with exponential backoff
# and jitter, but never retry a missing key, which is a config error that
# will fail identically every time.
#
# Retry on ProductAnalysisError (every wrapped API failure) rather than "not
# RuntimeError": ProductAnalysisError *is* a RuntimeError, so the old
# predicate excluded it and a single 429 ended the run after one attempt.
# reraise=True hands the caller the ProductAnalysisError, not a RetryError.
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=10),
    retry=retry_if_exception_type(ProductAnalysisError),
    reraise=True,
)
def _invoke_model(prompt: str):
    """One model call, rate-limited and retried.

    Without this, a single 429 or dropped connection ended the whole run with
    a raw traceback. ``ProductAnalysisError`` gives the caller something it
    can catch and explain instead.
    """
    LIMITER.acquire()  # shared budget across all three agents
    try:
        return _get_model().invoke(prompt)
    except RuntimeError:
        raise  # missing key: surfaced as-is, not retried
    except Exception as error:
        raise ProductAnalysisError(
            f"Agent 1 could not analyse the product ({error.__class__.__name__}): {error}"
        ) from error


def _known_industries_only(industries: list) -> list:
    """Keep only names from ALLOWED_INDUSTRIES, in order, without duplicates.

    The prompt tells the model to use the taxonomy and nothing else, but
    nothing enforced it: a hallucinated category used to flow straight into
    the output. Matched case-insensitively so "cybersecurity" still counts.
    """
    by_normalized = {name.strip().lower(): name for name in ALLOWED_INDUSTRIES}
    kept: list = []
    for raw_name in industries or []:
        name = by_normalized.get(str(raw_name).strip().lower())
        if name is None:
            logger.warning("ignoring industry %r: not in the taxonomy", raw_name)
        elif name not in kept:
            kept.append(name)
    return kept


def analyze_product(
    product_name: str,
    product_description: str,
    sender_name: str,
    sender_company_name: str,
    sender_email: str,
    sender_phone: str,
    preferred_city: str | None = None,
    requested_company_count: int | None = None
):

    taxonomy = "\n".join(
        f"- {industry}"
        for industry in ALLOWED_INDUSTRIES
    )

    prompt = f"""
You are Agent 1 — Prospect Discovery in the SILAH multi-agent system.

Your job is to understand the user's product and create a profile
that Agent 2 can use to search the existing company dataset.

Product Name:
{product_name}

Product Description:
{product_description}

Allowed Industry Taxonomy:
{taxonomy}

Your tasks:

1. Select the industries that best fit the product.

2. You MUST select industries only from the provided taxonomy.
   Do not create, rename, merge, or invent industry categories.

3. Generate a buyer_profile describing the type of company
   most likely to benefit from this product.

The buyer_profile should describe the potential buyer company,
not the product itself.

It may include characteristics such as:
- business type
- operational needs
- relevant challenges
- workforce characteristics
- likely reasons for needing the product

Do NOT:
- search for companies
- name specific companies
- calculate fit scores
- rank companies
- find contacts
- generate outreach messages

If the product description is too vague to confidently identify
at least one industry:

- return an empty icp_industries list
- provide one short clarification_question
- do not guess

If the description is clear enough:
- return suitable icp_industries
- generate the buyer_profile
- set clarification_question to null
"""

    analysis = _invoke_model(prompt)
    analysis.icp_industries = _known_industries_only(analysis.icp_industries)

    sender_info = SenderInfo(
        name=sender_name,
        company_name=sender_company_name,
        email=sender_email,
        phone=sender_phone
    )

    search_preferences = SearchPreferences(
        preferred_city=preferred_city,
        requested_company_count=(
            requested_company_count
            if requested_company_count is not None
            else 5
        )
    )

    # Only three fields differ between the two outcomes; sender_info and
    # search_preferences are the same either way, so build the result once.
    ready = bool(analysis.icp_industries)
    return Agent1Output(
        status="ready" if ready else "needs_clarification",
        icp_industries=analysis.icp_industries if ready else [],
        buyer_profile=analysis.buyer_profile if ready else "",
        sender_info=sender_info,
        search_preferences=search_preferences,
        clarification_question=None if ready else (
            analysis.clarification_question or DEFAULT_CLARIFICATION_QUESTION
        ),
    )


# Each prompt is (argument name, prompt text, required). The optional two are
# converted below; everything else is passed through as typed.
CLI_PROMPTS = [
    ("product_name", "Enter product name", True),
    ("product_description", "Enter product description", True),
    ("sender_name", "Enter sender name", True),
    ("sender_company_name", "Enter sender company name", True),
    ("sender_email", "Enter sender email", True),
    ("sender_phone", "Enter sender phone", True),
    ("preferred_city", "Enter preferred city (optional)", False),
    ("requested_company_count", "Enter number of companies (optional, default = 5)", False),
]


def prompt_for_inputs() -> dict:
    """Ask for every analyze_product argument on stdin; blank optionals become None."""
    answers = {}
    for name, text, required in CLI_PROMPTS:
        value = input(f"{text}: ").strip()
        answers[name] = value if (value or required) else None

    count = answers["requested_company_count"]
    if count is not None:
        try:
            answers["requested_company_count"] = int(count)
        except ValueError:
            print(f"{count!r} is not a whole number; using the default of 5.")
            answers["requested_company_count"] = None
    return answers


if __name__ == "__main__":
    result = analyze_product(**prompt_for_inputs())
    print(result.model_dump_json(indent=2))
