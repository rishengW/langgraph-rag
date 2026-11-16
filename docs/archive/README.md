# Historical Archive

Files below this directory are dated design notes, refactor plans, and process
snapshots. They record what was true or planned when written; they are **not**
current implementation instructions.

For current behavior, use:

- `README.md` for configuration and runtime behavior.
- `ARCHITECTURE.md` and `docs/workflow-graphs.md` for architecture.
- `src/backend/web_search/SKILL.md` for the current search-provider registry.

In particular, older references to Bing as the configured default or to an
automatic `bing → baidu → duckduckgo` fallback are superseded. The configured
default is Tavily when `TAVILY_API_KEY` is present, automatic HTML fallback uses
Bing/Baidu only, and DuckDuckGo requires explicit selection.
