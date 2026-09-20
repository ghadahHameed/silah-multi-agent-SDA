# Running the SILAH demo

```bash
python demo_full_pipeline.py
```

You will be asked for a product name and description, your sender details (name, company,
email, phone), a target city (Riyadh, Jeddah or Dammam) and how many companies to shortlist.
All three agents then really run against the 500-company dataset, which takes about a minute
and makes real API calls.

Each drafted email is printed in full for review and you are asked to approve it one at a
time. Approving one sends a **real email**, which arrives in the inbox configured as
`SILAH_SMTP_SENDER_EMAIL` in `.env`. It is never sent to the company shown in the draft: the
company's real address is displayed for realism only, and every message goes to that one demo
inbox instead. Answer `n` to skip a draft and nothing is sent.

Some shortlisted companies have no email address in the dataset. Those are reported as "no
contact on file" and no draft is written for them, which is the system flagging them for human
research rather than a fault.
