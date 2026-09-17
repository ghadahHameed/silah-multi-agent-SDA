"""Manual check of Agent 3 on two hand-written contacts.

Not part of the automated suite (that is test_orchestrator.py, which fakes
the model): this one makes real API calls, so it needs SILAH_OPENAI_API_KEY.

It runs in the default dry-run mode, so both companies are only DRAFTED --
no approval prompt, no SMTP. Pass dry_run=False to run_outreach_agent to go
through the approval step and send for real.

Run with:  python test_outreach.py
"""

from outreach_agent import ContactResearch, run_outreach_agent


def main():
    my_name = "Aisha"
    my_company = "Silah Solutions"
    my_email = "aisha@silah.com"
    my_phone = "+966500000000"
    my_app_password = "DUMMY_PASSWORD"
    
    product = "Silah: AI Multi-Agent Outbound System"

    stc_data = ContactResearch(
        company_id="SA-001",
        company_name="Saudi Telecom Company (stc)",
        company_email="info@stc.com.sa",
        research_status="Completed"
    )
    
    elm_data = ContactResearch(
        company_id="SA-002",
        company_name="Elm Company",
        company_email=None,
        research_status="Completed"
    )
    
    print("\n--- Test 1: STC ---")
    result1 = run_outreach_agent(
        stc_data, 
        product, 
        my_name, 
        my_company, 
        my_email, 
        my_phone, 
        my_app_password
    )
    print(f"Final Status: {result1.outreach_status}")  # DRAFT: written, not sent
    print(f"Saved Email Subject: {result1.email_subject}")
    print(f"Reason: {result1.status_reason}")
    
    print("\n--- Test 2: Elm ---")
    result2 = run_outreach_agent(
        elm_data, 
        product, 
        my_name, 
        my_company, 
        my_email, 
        my_phone, 
        my_app_password
    )
    print(f"Final Status: {result2.outreach_status}")  # REVIEW: no address on file
    print(f"Saved Email Subject: {result2.email_subject}")
    print(f"Reason: {result2.status_reason}")

if __name__ == "__main__":
    main() 