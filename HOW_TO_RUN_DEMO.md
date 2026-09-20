# Running the SILAH demo

```bash
python demo_full_pipeline.py
```

You will be asked for a product name and description, your sender details (name, company,
email, phone), a target city (Riyadh, Jeddah or Dammam) and how many companies to shortlist.
All three agents then really run against the 500-company dataset, which takes about a minute
and makes real API calls.

Each drafted email is printed in full for review and you are asked to approve it one at a
time. Approving one sends a **real email**. It is never sent to the company shown in the
draft: the company's real address is displayed for realism only, and every message goes to a
single demo inbox instead. Answer `n` to skip a draft and nothing is sent.

Where that demo inbox is depends on `.env`. If `DEMO_RECIPIENT_EMAIL_OVERRIDE` is set, mail
goes there, which is useful when you want the demo to look like outreach landing in a
company's inbox. If it is not set, mail goes to `SILAH_SMTP_SENDER_EMAIL`, the sending account
itself, so the run simply mails you. The script prints the resolved address at startup and on
every draft, and refuses to run if neither is set.

Some shortlisted companies have no email address in the dataset. Those are reported as "no
contact on file" and no draft is written for them, which is the system flagging them for human
research rather than a fault.
