---
title: Enterprise plan guide
tiers: [enterprise]
---
# Enterprise plan guide

## SSO and SAML setup
Enterprise workspaces can enforce SAML single sign-on with Okta, Microsoft Entra ID, Google Workspace or any SAML 2.0 provider. Configure it under Admin, Security, SSO by uploading your identity provider metadata. Once SSO is enforced, password sign-in is disabled for all members except one break-glass owner account.

## SCIM user provisioning
SCIM 2.0 provisioning creates, updates and deactivates users automatically from your identity provider. Generate a SCIM token under Admin, Security, SCIM. Deactivated users free up their seat immediately.

## Audit logs
Enterprise audit logs record sign-ins, permission changes, exports and deletions for 1 year. They can be streamed to Splunk, Datadog or an S3 bucket.

## API rate limits on Enterprise
The Enterprise API allows 5,000 requests per minute per workspace, and higher limits can be added to the contract.

## Data residency
Enterprise customers can choose to store data in the US, EU (Frankfurt) or Australia (Sydney). Moving an existing workspace between regions is done by the account team and takes about 48 hours of read-only time.
