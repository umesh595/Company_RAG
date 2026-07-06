# Security And Compliance Notes

This project handles financial documents and may be deployed for regulated enterprise teams. Production deployments should implement the controls below before customer rollout.

## Required Controls

- SSO with SAML or OAuth
- Role-based access control
- Tenant isolation
- Document-level permissions
- Audit logs for uploads, queries, answers, and exports
- Encryption at rest and in transit
- Secret management outside source code
- Data retention and deletion policies
- Admin-managed workspaces
- Private deployment option for regulated customers

## LLM Data Controls

- Keep customer documents out of model training paths.
- Send only retrieved excerpts, not entire corpora, to external LLMs.
- Provide an option to run with private/local models.
- Log model, prompt version, retrieved chunk IDs, and answer metadata.
- Redact secrets and personal data where required by customer policy.

## Answer Trust Controls

Every production answer should include:

- Source document
- Fiscal year
- Page number
- Table row or paragraph evidence
- Formula for calculated metrics
- Whether the value was extracted, computed, or generated
- Confidence and verification status

## Customer Readiness

Before enterprise rollout, prepare:

- Security architecture diagram
- Data flow diagram
- Access control matrix
- SOC 2 readiness plan
- Pen-test plan
- Incident response plan
- SLA and support process
