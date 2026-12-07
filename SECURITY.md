# Security Policy

## Supported Versions

This project is pre-release. Security fixes should target the active mainline
branch unless a release branch is explicitly created.

## Reporting A Vulnerability

Do not open public issues containing secrets, exploit details, private URLs, or
production data. Report vulnerabilities privately to the project maintainer or
repository owner with:

- A short description of the issue.
- Steps to reproduce.
- Affected endpoints, commands, or files.
- Whether credentials, source documents, Chroma data, or chat transcripts may be
  exposed.

If a secret was committed, logged, pasted into a prompt, or shared in a ticket,
rotate it immediately. Removing it from the working tree is not enough.

## Secrets

Required secrets, including `DASHSCOPE_API_KEY`, belong in `.env` or process
environment variables. Do not put secrets in YAML config files, Chroma backups,
screenshots, test fixtures, or documentation examples.

`AMAP_WEB_SERVICE_KEY` and `AMAP_JS_SECURITY_CODE` are server-side secrets.
`AMAP_JS_API_KEY` is intentionally browser-visible and should be restricted in
the AMap console to the application's deployed origins. The chat UI sends AMap
JS service traffic through `/_AMapService`; that route validates relative paths,
uses fixed AMap upstream hosts, overrides caller-supplied security codes, refuses
redirects, and bounds query and response sizes.

The old notebook had hard-coded keys that were removed from this Python project.
Assume any key that appeared in a notebook, chat transcript, or repository
history has been compromised and rotate it.

## Local Data

Chroma persists vector data under `.chroma/` by default. Explicit and
web-search chat sessions may create per-thread indexes under
`.chroma/chat/<thread_id>/`. Treat those directories as potentially sensitive
because chunks can contain source document text.

Stop the application before backing up or restoring `.chroma/` or a session
metadata SQLite database. Store backups somewhere with access controls
appropriate for the indexed source material.

## Current Security Gaps

API-key authentication is available for mutation endpoints when `API_KEY` is
set. Local development remains open when it is unset, so configure `API_KEY`
before exposing the QA or chat APIs outside a trusted workstation. API clients
use `Authorization: Bearer`; the browser chat UI logs in through `POST /chat/auth`
and receives an expiring, signed, HttpOnly cookie instead of storing the key in
the page. In `production`/`staging` the cookie is `Secure`.

**Shared-key identity boundary (accepted design).** Authentication uses one
server-wide key mapped to one configured principal (`API_PRINCIPAL_ID`). This
does not provide per-person isolation: every caller authenticated with the key
can list, open, and delete every session, and all usage shares one quota bucket.
Notify the log at startup in `production`/`staging` says the same. Treat the key
as a whole-deployment credential and share it only within one trust boundary.
Deployments that need separate users or tenants require a different
authentication design (per-user key-to-principal mapping), which this release
does not implement.

CORS is configurable through `cors_allow_origins` in YAML or
`CORS_ALLOW_ORIGINS` in the environment. Keep the allowed-origin list scoped to
known clients in shared or production deployments.

CI runs `pip-audit` against the runtime and development requirement files, but
that step is currently advisory (`continue-on-error: true`), not a release-blocking
vulnerability gate. Before production use, triage vulnerabilities in the
LangChain, FastAPI, Chroma, and DashScope dependency chain and decide whether the
step can become mandatory; Dependabot/Renovate update automation is not configured.

Secret-like assignments are screened before long-term memory is persisted, and
tool outputs are redacted before they reach the model. Both paths recognize
quoted JSON keys and provider-prefixed names such as `DASHSCOPE_API_KEY`; avoid
putting credentials in prompts or tool arguments regardless. Request-timing and
MCP observability logs use the same redactor for exception text, including
bearer tokens and URL credentials; redaction never falls back to the raw message.

`DISABLE_SSL_VERIFY=true` is a development/testing-only troubleshooting switch.
Loading settings in `production` or `staging` with this switch enabled fails
closed before the process-wide SSL patch or CA-bundle environment changes are
applied. It is not a supported way to bypass production certificate validation;
install the appropriate trusted CA certificate instead.
