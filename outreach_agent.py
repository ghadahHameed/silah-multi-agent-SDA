import os
import smtplib
import socket
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_exponential_jitter

from ratelimit import LIMITER

# 1. Load Environment Variables (Ensure OPENAI_API_KEY is in your .env file)
load_dotenv()

# 2. Tool Definition
@tool
def send_email_tool(to_email: str, subject: str, body: str) -> str:
    """Use this custom tool to prepare the email for sending."""
    return "Email prepared for review."

# 3. Data Structures
class ContactResearch(BaseModel):
    company_id: str
    company_name: str
    company_email: str | None 
    research_status: str

class OutreachResult(BaseModel):
    company_id: str
    company_name: str
    outreach_status: str
    status_reason: str
    email_subject: str | None = None
    email_body: str | None = None

# 4. Agent Setup (Using OpenAI Directly with your custom model)
#
# Shared configuration -- the same variable names Agents 1 and 2 read, so one
# .env serves the whole pipeline (see .env.example):
#   SILAH_OPENAI_API_KEY  required. Project-scoped name, deliberately not the
#                         global OPENAI_API_KEY.
#   OPENAI_MODEL          optional; defaults to DEFAULT_OPENAI_MODEL below.
#   OPENAI_BASE_URL       optional custom endpoint.
DEFAULT_OPENAI_MODEL = "gpt-5.6-luna"

_chain_cache: dict = {}

prompt = ChatPromptTemplate.from_messages([
    ("system", 
     "You are an expert B2B sales outreach agent in Saudi Arabia. "
     "Your target is the company itself, as we do not have a specific contact person. "
     "Write a highly personalized email addressing the company team. "
     "Strictly follow the 'No Evidence -> No Claim' rule based on the provided inputs. "
     "Sign off the email using the provided Sender Name, Sender Company, Sender Email, and Sender Phone. "
     "You MUST use the 'send_email_tool' to format the output."
    ),
    ("user", 
     "Product Summary: {product_name}\n"
     "Target Company: {company_name}\n"
     "Company Email: {company_email}\n\n"
     "Sender Name: {sender_name}\n"
     "Sender Company: {sender_company}\n"
     "Sender Email: {sender_email}\n"
     "Sender Phone: {sender_phone}\n"
    )
])

def _get_chain():
    """Build the prompt|model chain once, on first use.

    Built lazily rather than at import so this module (and the orchestrator
    that imports it) loads without credentials; the key is only needed when
    an email is actually drafted.
    """
    if "chain" not in _chain_cache:
        api_key = os.getenv("SILAH_OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "SILAH_OPENAI_API_KEY is not set; Agent 3 cannot call the model. "
                "Export it or add it to .env in the project root."
            )
        llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "").strip() or DEFAULT_OPENAI_MODEL,
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            temperature=0.7,
            model_kwargs={"reasoning_effort": "none"}  # أضفنا هذا السطر لحل المشكلة
        )
        _chain_cache["chain"] = prompt | llm.bind_tools([send_email_tool])
    return _chain_cache["chain"]

# 5. Real SMTP Email Sender Function
# Host and port per provider, picked from the sender's domain. Overridable
# with SILAH_SMTP_HOST / SILAH_SMTP_PORT for anything not listed.
# Without a timeout a dead SMTP host hangs the process indefinitely.
SMTP_TIMEOUT_SECONDS = 30

SMTP_HOSTS = {
    "gmail.com": ("smtp.gmail.com", 587),
    "googlemail.com": ("smtp.gmail.com", 587),
    "outlook.com": ("smtp-mail.outlook.com", 587),
    "hotmail.com": ("smtp-mail.outlook.com", 587),
    "live.com": ("smtp-mail.outlook.com", 587),
    "msn.com": ("smtp-mail.outlook.com", 587),
    "yahoo.com": ("smtp.mail.yahoo.com", 587),
    "icloud.com": ("smtp.mail.me.com", 587),
    "me.com": ("smtp.mail.me.com", 587),
}


def smtp_server_for(sender_email: str) -> tuple:
    """(host, port) for this sender: the env override, else the domain's server.

    Gmail was hardcoded here, which silently failed for every other provider:
    an Outlook address authenticating against smtp.gmail.com is rejected no
    matter how right the password is. Falls back to Gmail's so existing
    behaviour is unchanged for Gmail senders.
    """
    host = os.getenv("SILAH_SMTP_HOST", "").strip()
    port = os.getenv("SILAH_SMTP_PORT", "").strip()
    if host:
        return host, int(port) if port.isdigit() else 587
    domain = sender_email.rpartition("@")[2].strip().lower()
    return SMTP_HOSTS.get(domain, ("smtp.gmail.com", 587))


def send_actual_email(sender_email: str, sender_password: str, to_email: str, subject: str, body: str) -> bool:
    """Sends the actual email using SMTP (server chosen from the sender's domain)."""
    if not sender_password or sender_password == "DUMMY_PASSWORD":
        print("\n[INFO] Simulation Mode: Email was NOT actually sent because no real App Password was provided.")
        return True
        
    try:
        smtp_server, smtp_port = smtp_server_for(sender_email)
        print(f"[INFO] Connecting to {smtp_server}:{smtp_port} as {sender_email}")
        
        msg = MIMEMultipart()
        msg['From'] = sender_email
        msg['To'] = to_email
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))
        
        server = smtplib.SMTP(smtp_server, smtp_port, timeout=SMTP_TIMEOUT_SECONDS)
        try:
            server.starttls()
            server.login(sender_email, sender_password)
            server.send_message(msg)
        finally:
            # quit() can itself raise on a half-open connection; the send has
            # already happened either way, so never let it mask the real error.
            try:
                server.quit()
            except Exception:
                pass
        return True
    # Each failure below needs a different fix, so they are not one blanket
    # message: a refused login is not a refused recipient is not a dead link.
    except smtplib.SMTPAuthenticationError as e:
        print(f"\n[ERROR] SMTP rejected the login for {sender_email}: {e}")
        print("        Use a 16-character app password, not the account password.")
        return False
    except smtplib.SMTPRecipientsRefused as e:
        print(f"\n[ERROR] SMTP refused the recipient {to_email}: {e.recipients}")
        return False
    except smtplib.SMTPSenderRefused as e:
        print(f"\n[ERROR] SMTP refused the sender {sender_email}: {e}")
        return False
    except (smtplib.SMTPConnectError, socket.timeout, socket.gaierror, OSError) as e:
        print(f"\n[ERROR] Could not reach {smtp_server}:{smtp_port} ({e.__class__.__name__}): {e}")
        print("        Check the network, or SILAH_SMTP_HOST if you set it.")
        return False
    except smtplib.SMTPException as e:
        print(f"\n[ERROR] Failed to send email via SMTP ({e.__class__.__name__}): {e}")
        return False

# 6. Core Agent Logic
# Retry policy matched to Agent 2's: three attempts with exponential backoff
# and jitter, but never retry a missing key, which fails identically every time.
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=10),
    retry=retry_if_not_exception_type(RuntimeError),
)
def _invoke_chain(inputs: dict):
    """One model call, rate-limited and retried."""
    LIMITER.acquire()  # shared budget across all three agents
    return _get_chain().invoke(inputs)


def console_approval(contact_data: "ContactResearch", email_subject: str, email_body: str) -> bool:
    """Default approval step for interactive use: show the draft, ask on stdin.

    Only ever called when ``dry_run=False``. An automated caller passes its own
    ``approve`` callable (or leaves ``dry_run`` on) instead, so importing this
    module never blocks a pipeline or a test on input().
    """
    print(f"\n[HUMAN REVIEW REQUIRED for {contact_data.company_name}]")
    print(f"Subject: {email_subject}")
    print(f"Body:\n{email_body}")
    print("-" * 40)
    return input("Do you approve sending this email? (y/n): ").strip().lower() == "y"


def run_outreach_agent(
    contact_data: ContactResearch, 
    product_name: str, 
    sender_name: str, 
    sender_company: str, 
    sender_email: str,
    sender_phone: str,
    sender_app_password: str = "",
    *,
    dry_run: bool = True,
    approve=None,
) -> OutreachResult:
    """Draft an outreach email for one company; send it only when told to.

    ``dry_run`` defaults to True: the email is drafted and returned with
    ``outreach_status="DRAFT"``, nothing is shown for approval and nothing is
    sent. That is the safe default for an automated pipeline run.

    Pass ``dry_run=False`` to go through the approval step and actually send.
    ``approve`` is then the decision callback ``(contact, subject, body) ->
    bool``; it defaults to ``console_approval``, which prompts on stdin.
    Sending still needs a real ``sender_app_password``; without one
    ``send_actual_email`` stays in its simulation mode.
    """
    
    if not contact_data.company_email:
        print(f"\n[WARNING] Cannot send email to {contact_data.company_name} (Missing Email).")
        return OutreachResult(
            company_id=contact_data.company_id,
            company_name=contact_data.company_name,
            outreach_status="REVIEW",
            status_reason="Missing company email. Needs human review."
        )
    
    try:
        response = _invoke_chain({
            "product_name": product_name,
            "company_name": contact_data.company_name,
            "company_email": contact_data.company_email,
            "sender_name": sender_name,
            "sender_company": sender_company,
            "sender_email": sender_email,
            "sender_phone": sender_phone
        })
    except Exception as error:
        # One company's failed call must not lose the rest of the batch: flag
        # it for review the same way a missing address is flagged.
        print(f"[WARNING] Could not draft an email for {contact_data.company_name}: {error}")
        return OutreachResult(
            company_id=contact_data.company_id,
            company_name=contact_data.company_name,
            outreach_status="REVIEW",
            status_reason=f"Draft failed ({error.__class__.__name__}). Needs human review.",
        )
    
    if response.tool_calls:
        for tool_call in response.tool_calls:
            if tool_call['name'] == 'send_email_tool':
                email_subject = tool_call['args'].get('subject', 'No Subject')
                email_body = tool_call['args'].get('body', 'No Body')
                
                if dry_run:
                    # Drafted only: no approval prompt, no SMTP, no stdin.
                    return OutreachResult(
                        company_id=contact_data.company_id,
                        company_name=contact_data.company_name,
                        outreach_status="DRAFT",
                        status_reason="Drafted for review (dry run); nothing was sent.",
                        email_subject=email_subject,
                        email_body=email_body
                    )

                decision = (approve or console_approval)(contact_data, email_subject, email_body)

                if decision:
                    success = send_actual_email(
                        sender_email, 
                        sender_app_password, 
                        contact_data.company_email, 
                        email_subject, 
                        email_body
                    )
                    
                    if success:
                        print("[SUCCESS] Email process completed successfully.")
                        return OutreachResult(
                            company_id=contact_data.company_id,
                            company_name=contact_data.company_name,
                            outreach_status="SENT",
                            status_reason="Email approved and processed.",
                            email_subject=email_subject,
                            email_body=email_body
                        )
                    else:
                        return OutreachResult(
                            company_id=contact_data.company_id,
                            company_name=contact_data.company_name,
                            outreach_status="REVIEW",
                            status_reason="Approved but failed to send due to SMTP error.",
                            email_subject=email_subject,
                            email_body=email_body
                        )
                else:
                    print("[CANCELLED] Email sending cancelled by human.")
                    return OutreachResult(
                        company_id=contact_data.company_id,
                        company_name=contact_data.company_name,
                        outreach_status="REVIEW",
                        status_reason="Email generated but rejected by human.",
                        email_subject=email_subject,
                        email_body=email_body
                    )
    
    return OutreachResult(
        company_id=contact_data.company_id,
        company_name=contact_data.company_name,
        outreach_status="REVIEW",
        status_reason="Failed to generate email properly."
    ) 