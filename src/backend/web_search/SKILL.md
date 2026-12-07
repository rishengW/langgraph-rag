# Web Search Providers

`WEB_SEARCH_PROVIDER` selects the discovery backend used by the web-search
pipeline. The table below is the authoritative provider registry; the test
`tests/test_web_search_recency.py::test_web_search_skill_provider_table_matches_factory_registry`
keeps this table in sync with `SUPPORTED_PROVIDER_NAMES` in
`src/backend/web_search/factory.py`.

| Provider | Type | Credential |
| --- | --- | --- |
| `serper` | JSON API | `serper_api_key` |
| `brave` | JSON API | `brave_search_api_key` |
| `tavily` | JSON API | `tavily_api_key` |
| `bing_api` | JSON API | `bing_search_api_key` |
| `bing` | HTML | none (keyless HTML scrape) |
| `baidu` | HTML | none (keyless HTML scrape) |
| `duckduckgo` | HTML | none (keyless HTML scrape) |

JSON API providers require their credential field to be set; HTML providers
work without configuration. Unknown names raise a `ValueError` listing the
supported choices. The configured default provider is `tavily`, which requires
`tavily_api_key`; without that key it is skipped. Automatic HTML fallback uses
Bing/Baidu only. DuckDuckGo is manual-only: select it as `web_search_provider`
or include it in `web_search_providers`.

## Outbound fetch safety

All production HTTP, PDF, and Playwright content loaders use the public
destination policy in `src/utils/url_security.py`. It accepts only public HTTP(S)
destinations, rejects credentials and non-public hosts/IPs, resolves DNS on every
request, validates redirect targets, and checks the connected socket peer against
the approved DNS answers. Private networks, loopback, link-local addresses,
cloud metadata endpoints, and DNS-rebinding peers are refused. This policy also
applies to `web_fetch`, `summarize_url`, and the shared RAG document loader; an
explicit private-source allowlist is not currently supported.
