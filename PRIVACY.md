> **Draft for review — not legal advice. Last updated: 24 Dec 2026.**

# Privacy notice — ThermoCache demo

This repository contains a research/demo dashboard and API that run on **simulated GPU data**.

**Operator:** [Business legal name], [Address]. Contact: [Contact email].
**Grievance officer (India, DPDP Act 2023):** [Grievance officer name], [Grievance contact email].

## What data is processed
- **Requests you send to the API** (for example a test prompt or context identifier submitted from the dashboard) are processed in memory to produce a simulated scheduling decision. They are not written to a database by this code and are lost when the server restarts.
- **Technical data**: the server sees your IP address for rate limiting (kept in memory for about one minute) and may write standard server logs.
- No user accounts, no payments, no cookies and no analytics or tracking are used by this code.

Please do not submit personal or confidential information in test prompts.

## Third parties (sub-processors)
This code does not send data to any third-party service. If you deploy it, your hosting provider ([Hosting provider]) processes request data on your behalf and should be listed here.

## Retention
In-memory data is cleared on restart. Server logs are kept for [retention period] and then deleted.

## Your rights
Under India's Digital Personal Data Protection Act 2023 (and, where applicable, the GDPR or CCPA) you may ask to access, correct or erase personal data about you, withdraw consent, and raise a grievance with the grievance officer above. You may also complain to the Data Protection Board of India or your local data protection authority.

## Children
This demo is not directed at children. Under the DPDP Act, processing personal data of anyone under 18 requires verifiable parental consent; do not use the demo with children's data.

## Changes
Changes to this notice will be shown by updating the date above.
