# SSO and Security

## Single sign-on (SAML)

SAML 2.0 single sign-on is available on the **Business and Enterprise** plans. Supported
identity providers include Okta, Microsoft Entra ID, Google Workspace and OneLogin.
Admins configure SSO from **Settings → Security → SSO**. Once SSO is enforced, members
can no longer sign in with a password.

## SCIM provisioning

Automatic user provisioning and deprovisioning via SCIM 2.0 is available on the
**Enterprise plan only**. Without SCIM, removing a user from your identity provider does
not remove them from Brightline; an Admin must deactivate them manually.

## Two-factor authentication

Any user can enable two-factor authentication (2FA) with an authenticator app. Admins
on paid plans can require 2FA for everyone in the workspace. SMS is not supported as a
second factor.

## Sessions

Sessions expire after 30 days of inactivity by default. On the Enterprise plan, Admins
can shorten the session timeout to as little as 1 hour.

## Network controls

IP allowlisting is available on the Enterprise plan. When enabled, Brightline can only
be accessed from the listed IP ranges, including through the API.

## Encryption and compliance

All data is encrypted in transit with TLS 1.2 or higher and at rest with AES-256.
Brightline holds a SOC 2 Type II report, which Enterprise customers can request under
NDA. Data is hosted in the EU (Frankfurt) or the US (Virginia); the region is chosen
when the workspace is created and cannot be changed later.
