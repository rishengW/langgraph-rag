"""FastAPI application for the only Subscribers chat agent.

Endpoints
---------

* ``POST /chat``  — start a new chat session. Optionally accepts
  ``urls`` (explicit sources) or triggers web search.
  Returns a ``thread_id`` the client uses for subsequent turns.
* ``POST /chat/{thread_id}/message`` — send the next user turn,
  receive the assistant's reply.
* ``GET  /chat/{thread_id}/history`` — read the full transcript so
  the UI can repaint after a reload.
* ``POST /chat/{thread_id}/upload`` — accept file uploads for a session.
* ``DELETE /chat/{thread_id}/files/{filename}`` — remove one uploaded
  file from a session so the model can no longer read it.
* ``DELETE /chat/{thread_id}`` — drop a session from memory.
* ``GET /health``  — liveness probe.
* ``GET /``        — serves the chat UI.
"""

from __future__ import annotations

import asyncio
import hmac
import inspect
import logging
import re
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, TypeAlias

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from starlette.background import BackgroundTask

from src.backend.application import (
    ChatApplicationService,
    SessionLifecycleDependencies,
    SessionLifecycleService,
    StartSessionRequest,
    TurnExecutionDependencies,
    TurnExecutionService,
    TurnRequest,
    delete_indexed_upload,
    index_saved_upload,
    serialize_history,
)
from src.backend.graph.builder import build_lightweight_graph
from src.backend.graph.metrics import MetricsCollector, MetricsSnapshot
from src.backend.graph.nodes.condense import condense_followup_question
from src.backend.logging_config import configure_application_logging
from src.backend.memory.recall import build_turn_messages
from src.backend.memory.store import get_memory_store
from src.backend.security import (
    Principal,
    QuotaBudget,
    QuotaLimits,
    QuotaManager,
    usage_scope,
)
from src.backend.sessions import (
    ChatSession,
    ChatSessionRegistry,
    SQLiteMemorySaver,
    SQLiteStorage,
    _settings_for_session,
)
from src.backend.web_search import discover_urls_from_web
from src.config import Settings, load_cors_allow_origins, load_settings
from src.config.environments import UnknownEnvironmentError, active_environment
from src.errors import ResourceNotFoundError

from ..api.amap_proxy import (
    AMAP_PROXY_RATE_LIMIT,
    AMAP_PROXY_RATE_WINDOW_SECONDS,
    AMapProxyError,
    ClientRateLimiter,
    build_amap_client_config,
    fetch_amap_proxy_response,
)
from ..api.auth import (
    UI_AUTH_COOKIE_NAME,
    UI_AUTH_MAX_AGE_SECONDS,
    _configured_api_key,
    build_ui_auth_token,
    is_valid_ui_auth_token,
    require_admin_api_key,
    require_principal,
    ui_auth_cookie_is_secure,
)
from ..api.dependencies import (
    chat_dependency_health_response,
    chat_readiness_response,
    close_lifecycle_resource,
    configure_cors,
    get_chat_graph_factory_lock,
    get_config,
    get_metrics,
    get_quota_manager,
    get_session_registry,
    initialize_chat_app_state,
    liveness_response,
)
from ..api.errors import register_error_handlers
from ..api.models import (
    ChatAuthRequest,
    HistoryResponse,
    HistoryTurn,
    MessageRequest,
    MessageResponse,
    SessionListResponse,
    SessionSummaryItem,
    StartChatRequest,
    StartChatResponse,
    UploadedFile,
    UploadResponse,
)
from ..api.streaming import format_sse
from ..api.upload_security import UploadBodyLimitMiddleware
from .graph import build_chat_graph
from .memory_hooks import (
    after_turn,
    build_extraction_runtime,
    on_session_start,
)
from .uploads import (
    ALLOWED_UPLOAD_SUFFIXES,
    UploadError,
    build_upload_context_note,
    delete_session_upload,
    list_session_uploads,
    list_session_uploads_detailed,
    sanitize_filename,
    save_upload_stream,
    session_upload_dir,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Content types for session-file downloads. Anything absent falls back to
# application/octet-stream so an unexpected type is never served as inline
# HTML/script by a browser.
DOWNLOAD_MEDIA_TYPES = {
    ".csv": "text/csv",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".go": "text/x-go",
    ".groovy": "text/x-groovy",
    ".hs": "text/x-haskell",
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".yaml": "text/yaml",
    ".yml": "text/yaml",
    ".jl": "text/x-julia",
    ".log": "text/plain",
    ".lua": "text/x-lua",
    ".m": "text/x-matlab",
    ".md": "text/markdown",
    ".pdf": "application/pdf",
    ".php": "text/x-php",
    ".pl": "text/x-prolog",
    ".r": "text/x-r",
    ".rb": "text/x-ruby",
    ".rs": "text/rust",
    ".sh": "text/x-shellscript",
    ".bash": "text/x-shellscript",
    ".sql": "application/sql",
    ".swift": "text/x-swift",
    ".tex": "text/x-tex",
    ".txt": "text/plain",
    ".ts": "text/typescript",
    ".tsx": "text/typescript",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".zip": "application/zip",
}

SettingsDep: TypeAlias = Annotated[Settings, Depends(get_config)]
SessionRegistryDep: TypeAlias = Annotated[ChatSessionRegistry, Depends(get_session_registry)]
GraphFactoryLockDep: TypeAlias = Annotated[asyncio.Lock, Depends(get_chat_graph_factory_lock)]
MetricsDep: TypeAlias = Annotated[MetricsCollector, Depends(get_metrics)]
QuotaManagerDep: TypeAlias = Annotated[QuotaManager, Depends(get_quota_manager)]
PrincipalDep: TypeAlias = Annotated[Principal, Depends(require_principal)]


# ---- helpers --------------------------------------------------------------


def _serialize_messages(messages: Iterable[Any]) -> list[HistoryTurn]:
    """Compatibility wrapper around the application history serializer."""

    return [
        HistoryTurn(
            role=turn.role,
            content=turn.content,
            artifacts=list(turn.artifacts),
            attachments=list(turn.attachments),
        )
        for turn in serialize_history(messages)
    ]


def _session_database_paths(settings: Settings) -> tuple[Path, Path]:
    base_dir = Path(settings.chroma_dir) / "chat"
    return base_dir / "sessions.sqlite3", base_dir / "checkpoints.sqlite3"


def _session_edit_root(settings: Settings, thread_id: str) -> Path | None:
    """Return the per-session upload dir used to confine document editing.

    Returns ``None`` when there is no thread to scope to, which makes the
    editing tools unavailable rather than falling back to a shared root.
    """

    if not thread_id:
        return None
    return session_upload_dir(settings, thread_id)


def _call_graph_factory(
    factory: Any,
    settings: Settings,
    **kwargs: Any,
) -> Any:
    """Call a graph factory with only the keywords its signature accepts.

    The chat API is intentionally compatible with injected legacy factories
    used by downstream callers and tests. Signature filtering preserves that
    seam without catching a ``TypeError`` raised from inside the factory.
    """

    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(settings, **kwargs)

    parameters = signature.parameters
    accepts_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    accepted_names = set(parameters)
    supported = (
        kwargs
        if accepts_kwargs
        else {name: value for name, value in kwargs.items() if name in accepted_names}
    )
    settings_parameter = parameters.get("settings")
    if settings_parameter is not None and settings_parameter.kind is inspect.Parameter.KEYWORD_ONLY:
        return factory(settings=settings, **supported)
    return factory(settings, **supported)


def _build_chat_graph_for_session(
    settings: Settings,
    rebuild_vectorstore: bool,
    checkpointer: Any,
    thread_id: str = "",
) -> Any:
    session_root = _session_edit_root(settings, thread_id)
    return _call_graph_factory(
        build_chat_graph,
        settings,
        rebuild_vectorstore=rebuild_vectorstore,
        checkpointer=checkpointer,
        session_root=session_root,
        thread_id=thread_id,
    )


def _build_lightweight_chat_graph_for_session(
    settings: Settings,
    checkpointer: Any,
    thread_id: str = "",
) -> Any:
    """Build the direct web-search chat graph for discovered one-shot URLs."""

    return _call_graph_factory(
        build_lightweight_graph,
        settings,
        checkpointer=checkpointer,
        session_root=_session_edit_root(settings, thread_id),
        thread_id=thread_id,
    )


def _restore_persisted_sessions(
    registry: ChatSessionRegistry,
    storage: SQLiteStorage,
    base_settings: Settings,
    checkpointer: Any,
) -> int:
    restored = 0
    for metadata in storage.list_metadata():
        urls = list(metadata.source_urls) or list(base_settings.source_urls)
        if metadata.source_mode == "web_search" and base_settings.web_search_lightweight:
            # Lightweight chat owns discovery inside the graph. Persisted URLs
            # remain session metadata for the UI, but must not become the next
            # turn's implicit source set.
            settings = replace(base_settings, source_urls=[])
            graph = _build_lightweight_chat_graph_for_session(
                settings, checkpointer, metadata.thread_id
            )
        else:
            graph_settings = (
                replace(base_settings, web_search_enabled=False)
                if metadata.source_mode == "web_search"
                else base_settings
            )
            settings = _settings_for_session(
                graph_settings,
                urls,
                metadata.thread_id,
                metadata.isolated_chroma,
            )
            graph = _build_chat_graph_for_session(
                settings,
                rebuild_vectorstore=False,
                checkpointer=checkpointer,
                thread_id=metadata.thread_id,
            )
        session = registry.restore(graph=graph, settings=settings, metadata=metadata)
        register_owner = getattr(checkpointer, "register_owner", None)
        if session.owner is not None and callable(register_owner):
            register_owner(session.thread_id, session.owner)
        restored += 1
    return restored


def _graph_inputs_for_turn(
    session: ChatSession,
    message: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Build graph inputs for one chat turn.

    The session's current ``source_urls`` are seeded into graph state so a
    freshly web-search-refreshed URL set overwrites any stale ``source_urls``
    left in the per-thread checkpoint by a previous turn. Without this, the
    ``merge`` node re-ranks the previous turn's URLs ahead of the current
    turn's freshly discovered URLs (equal hit counts, but better provider
    rank), so every later question keeps fetching the first turn's pages.

    When the session has newly uploaded files (present on disk but not yet
    announced to the model), a ``SystemMessage`` listing their tool-ready
    paths is prepended so the LLM knows the exact path to pass to the file
    tools. Already-announced files are tracked on the session so the note is
    not repeated every turn.

    When long-term memory is enabled with automatic recall, a memory
    ``SystemMessage`` is placed ahead of the upload note. Both are stripped
    from the transcript the history endpoint returns.
    """

    # Consume the queued upload snapshots: they ride on this turn's human
    # message (checkpointed), so later turns must not repeat them.
    turn_attachments = list(getattr(session, "pending_turn_attachments", []) or [])
    if turn_attachments:
        session.pending_turn_attachments = []

    turn_messages: list[Any] = []
    if settings is not None:
        turn_messages = build_turn_messages(
            settings,
            thread_id=getattr(session, "thread_id", None),
            message=message,
            upload_note=_new_upload_context(session, settings),
            attachments=turn_attachments,
        )
    else:
        turn_messages.append(HumanMessage(content=message))

    inputs: dict[str, Any] = {"messages": turn_messages}
    if (
        session.source_mode == "web_search"
        and settings is not None
        and settings.web_search_lightweight
    ):
        # URL-direct turns: when the message is dominated by a URL ("what
        # does this link say?"), skip the search fan-out and ground the
        # answer on the linked page instead.
        direct_urls = _direct_fetch_urls(message)
        if direct_urls:
            inputs["direct_fetch_urls"] = direct_urls
            inputs["source_urls"] = direct_urls
            inputs["source_mode"] = "web_search"
            inputs["web_answer_attempts"] = 0
            inputs["web_answer_no_readable_content"] = False
            inputs["expansion_attempted"] = True
            return inputs
        # A web-search turn must not inherit the previous question's pages
        # from the checkpoint. The graph will populate this list from the
        # current turn's search results.
        inputs["current_question"] = message
        inputs["source_urls"] = []
        inputs["source_mode"] = "web_search"
        inputs["sub_questions"] = []
        inputs["expanded_queries"] = []
        inputs["search_queries"] = []
        inputs["web_search_results"] = []
        inputs["web_search_result_metadata"] = []
        inputs["web_answer_attempts"] = 0
        inputs["web_answer_no_readable_content"] = False
        inputs["expansion_attempted"] = False
    elif session.source_urls:
        inputs["source_urls"] = list(session.source_urls)
        inputs["source_mode"] = session.source_mode
    return inputs


# A URL-direct message is one where a link IS the question ("look at this
# page"). Reuse the web_answer URL pattern, which already refuses URLs glued
# to CJK prose, and require the link to sit outside the trailing prose: only
# a short "URL, (comma) help me read it" tail is allowed after the link.
_URL_DIRECT_RE = re.compile(r"https?://[^\s<>()\[\]{}\u3000-\u303f\uff00-\uffef\u4e00-\u9fff]+")
# Reading-intent tail: a short phrase AFTER the link that asks to read it
# ("能帮我看看这个链接里面是什么内容？"). Any link-adjacent filler plus common
# read/summarize verbs; a tail longer than this or naming a topic (search-like)
# keeps the normal search route.
_URL_DIRECT_TAIL_RE = re.compile(
    r"^[\s,，、;：:。.！!？?\-—~]*(?:帮我|请|麻烦|能|可以|看看|看一下|瞧瞧|读|看|"
    r"这个|这个链接|链接|里面|页面|网页|内容|讲了|说|是什么|什么|吗|？|\?)*"
    r"[\s,，、;：:。.！!？?\-—~]*$"
)


def _direct_fetch_urls(message: str) -> list[str]:
    """Return the message's URL(s) when the link dominates the message.

    Heuristic: the message must contain at least one http(s) URL, and the
    text after the LAST URL must be a short reading-intent phrase (e.g.
    "，能帮我看看这个链接里面是什么内容？"). A longer, topic-bearing
    question after the URL means the link is an accessory to a search
    question, not the subject.
    """

    text = (message or "").strip()
    if "http://" not in text and "https://" not in text:
        return []
    matches = list(_URL_DIRECT_RE.finditer(text))
    if not matches:
        return []
    # The link must BE the question, not an accessory: reject a topic-bearing
    # head ("宇树科技最新消息 https://...") and allow only a reading-intent
    # tail ("...，能帮我看看这个链接里面是什么内容？").
    head = text[: matches[0].start()]
    if head.strip() and not _URL_DIRECT_TAIL_RE.match(head):
        return []
    tail = text[matches[-1].end() :]
    if not _URL_DIRECT_TAIL_RE.match(tail):
        return []
    seen: set[str] = set()
    urls: list[str] = []
    for match in matches:
        url = match.group(0).rstrip(".,;)}]")
        if url and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def _new_upload_context(session: ChatSession, settings: Settings) -> str | None:
    """Return an upload-context note for files not yet announced, else None."""

    if not settings.file_read_enabled:
        return None
    try:
        available = list_session_uploads(settings, session.thread_id)
    except Exception as exc:
        logger.warning("Could not list uploads for thread %s: %s", session.thread_id, exc)
        return None

    new_paths = [p for p in available if p not in session.announced_uploads]
    if not new_paths:
        return None

    session.announced_uploads.update(new_paths)
    # Announce the full current set so the model always has every path, even
    # if an earlier note scrolled out of its effective context window.
    return build_upload_context_note(
        available,
        word_edit_enabled=settings.word_edit_enabled,
        text_edit_enabled=settings.text_edit_enabled,
        markdown_edit_enabled=settings.markdown_edit_enabled,
        typescript_edit_enabled=settings.typescript_edit_enabled,
        json_edit_enabled=settings.json_edit_enabled,
        jsonl_edit_enabled=settings.jsonl_edit_enabled,
        yaml_edit_enabled=settings.yaml_edit_enabled,
        r_edit_enabled=settings.r_edit_enabled,
        rust_edit_enabled=settings.rust_edit_enabled,
        go_edit_enabled=settings.go_edit_enabled,
        sql_edit_enabled=settings.sql_edit_enabled,
        php_edit_enabled=settings.php_edit_enabled,
        ruby_edit_enabled=settings.ruby_edit_enabled,
        latex_edit_enabled=settings.latex_edit_enabled,
        prolog_edit_enabled=settings.prolog_edit_enabled,
        haskell_edit_enabled=settings.haskell_edit_enabled,
        lua_edit_enabled=settings.lua_edit_enabled,
        julia_edit_enabled=settings.julia_edit_enabled,
        shell_edit_enabled=settings.shell_edit_enabled,
        matlab_edit_enabled=settings.matlab_edit_enabled,
        groovy_edit_enabled=settings.groovy_edit_enabled,
        swift_edit_enabled=settings.swift_edit_enabled,
        log_edit_enabled=settings.log_edit_enabled,
        powerpoint_edit_enabled=settings.powerpoint_edit_enabled,
        excel_edit_enabled=settings.excel_edit_enabled,
        csv_edit_enabled=settings.csv_edit_enabled,
    )


def _download_response(
    settings: Settings,
    thread_id: str,
    filename: str,
    *,
    on_close: Callable[[], None],
) -> FileResponse:
    safe_name = sanitize_filename(filename)
    if not safe_name or safe_name != filename:
        raise ResourceNotFoundError("Resource not found.")

    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_SUFFIXES:
        raise ResourceNotFoundError("Resource not found.")

    upload_dir = session_upload_dir(settings, thread_id)
    try:
        base = upload_dir.resolve()
        target = (base / safe_name).resolve()
    except OSError:
        raise ResourceNotFoundError("Resource not found.") from None
    if target.parent != base or not target.is_file():
        raise ResourceNotFoundError("Resource not found.")

    return FileResponse(
        target,
        media_type=DOWNLOAD_MEDIA_TYPES.get(suffix, "application/octet-stream"),
        filename=safe_name,
        background=BackgroundTask(on_close),
    )


def _relative_upload_path(*, settings: Settings, thread_id: str, filename: str) -> str:
    """Tool-ready relative path of one session upload, with the same guards.

    Used by the DELETE endpoint to remove the file's indexed chunks; shares
    the sanitize/containment rules of ``delete_session_upload`` so a mismatched
    name yields the same not-found behavior instead of deleting foreign chunks.
    """

    safe_name = sanitize_filename(filename)
    if not safe_name or safe_name != filename:
        raise ResourceNotFoundError("Resource not found.")
    upload_dir = session_upload_dir(settings, thread_id)
    root = Path(settings.file_read_root).expanduser().resolve()
    try:
        relative = (upload_dir / safe_name).resolve().relative_to(root).as_posix()
    except (ValueError, OSError):
        raise ResourceNotFoundError("Resource not found.") from None
    return relative


def _build_chat_application_service(
    *,
    settings: Settings,
    sessions: ChatSessionRegistry,
    graph_factory_lock: asyncio.Lock,
    checkpointer: Any,
    extraction_runtime: Any,
    metrics: MetricsCollector | None = None,
    quotas: QuotaManager | None = None,
) -> ChatApplicationService:
    """Compose transport-neutral chat services from existing infrastructure."""

    def purge_session_memory(memory_settings: Settings, thread_id: str) -> None:
        get_memory_store(memory_settings).purge_session(thread_id)

    lifecycle = SessionLifecycleService(
        settings=settings,
        sessions=sessions,
        graph_factory_lock=graph_factory_lock,
        checkpointer=checkpointer,
        dependencies=SessionLifecycleDependencies(
            discover_urls=discover_urls_from_web,
            build_graph=_build_chat_graph_for_session,
            build_lightweight_graph=_build_lightweight_chat_graph_for_session,
            settings_for_session=_settings_for_session,
            condense_question=condense_followup_question,
            on_session_start=lambda thread_id: on_session_start(
                extraction_runtime,
                new_thread_id=thread_id,
            ),
            upload_directory=session_upload_dir,
            purge_memory=purge_session_memory,
        ),
    )
    turns = TurnExecutionService(
        TurnExecutionDependencies(
            build_inputs=lambda session, message: _graph_inputs_for_turn(
                session,
                message,
                settings,
            ),
            checkpointer=checkpointer,
            metrics=metrics,
            after_turn=lambda thread_id: after_turn(
                extraction_runtime,
                thread_id=thread_id,
            ),
            sync_sources=lifecycle.sync_graph_owned_sources,
        )
    )
    return ChatApplicationService(
        lifecycle=lifecycle,
        turns=turns,
        quotas=quotas,
    )


def _quota_manager_for_settings(settings: Settings) -> QuotaManager:
    """Build one validated process-local principal/tenant quota generation."""

    return QuotaManager(
        QuotaLimits(
            principal=QuotaBudget(
                requests_per_minute=settings.quota_principal_requests_per_minute,
                concurrent_calls=settings.quota_principal_concurrent_calls,
                searches_per_minute=settings.quota_principal_searches_per_minute,
                tokens_per_minute=settings.quota_principal_tokens_per_minute,
                tool_calls_per_minute=settings.quota_principal_tool_calls_per_minute,
                retries_per_minute=settings.quota_principal_retries_per_minute,
                cost_units_per_minute=settings.quota_principal_cost_units_per_minute,
            ),
            tenant=QuotaBudget(
                requests_per_minute=settings.quota_tenant_requests_per_minute,
                concurrent_calls=settings.quota_tenant_concurrent_calls,
                searches_per_minute=settings.quota_tenant_searches_per_minute,
                tokens_per_minute=settings.quota_tenant_tokens_per_minute,
                tool_calls_per_minute=settings.quota_tenant_tool_calls_per_minute,
                retries_per_minute=settings.quota_tenant_retries_per_minute,
                cost_units_per_minute=settings.quota_tenant_cost_units_per_minute,
            ),
            max_tracked_identities=settings.quota_max_tracked_identities,
        )
    )


# ---- app factory ----------------------------------------------------------


def create_app(
    api_host: str = "127.0.0.1",
    api_port: int = 8001,
    config_file: str | Path | None = None,
) -> FastAPI:
    configure_application_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        from src.deployment import validate_single_instance_deployment

        extraction_runtime = None
        registry = None
        storage = None
        checkpointer = None

        async def cleanup() -> None:
            app.state.accepting_requests = False
            deadline = asyncio.get_running_loop().time() + 5.0
            if extraction_runtime is not None:
                await close_lifecycle_resource(
                    extraction_runtime.scheduler,
                    timeout_seconds=max(
                        0.001,
                        deadline - asyncio.get_running_loop().time(),
                    ),
                )
            if registry is not None:
                for thread_id in registry.list_ids():
                    session = registry.get(thread_id, touch=False)
                    if session is not None:
                        await close_lifecycle_resource(
                            session.graph,
                            timeout_seconds=max(
                                0.001,
                                deadline - asyncio.get_running_loop().time(),
                            ),
                        )
                try:
                    await asyncio.wait_for(
                        asyncio.to_thread(
                            registry.stop_background_cleanup,
                            max(0.0, deadline - asyncio.get_running_loop().time()),
                        ),
                        timeout=max(
                            0.001,
                            deadline - asyncio.get_running_loop().time(),
                        ),
                    )
                except TimeoutError:
                    logger.warning("Session cleanup worker did not stop before the deadline")
            await close_lifecycle_resource(
                checkpointer,
                timeout_seconds=max(0.001, deadline - asyncio.get_running_loop().time()),
            )
            await close_lifecycle_resource(
                storage,
                timeout_seconds=max(0.001, deadline - asyncio.get_running_loop().time()),
            )

        try:
            logger.info("Loading settings for chat app...")
            settings = (
                load_settings() if config_file is None else load_settings(config_file=config_file)
            )
            validate_single_instance_deployment()
            if settings.api_key:
                try:
                    environment = active_environment()
                except UnknownEnvironmentError:
                    environment = "unknown"
                if environment in {"production", "staging"}:
                    logger.warning(
                        "Shared API-key identity mode: every authenticated caller is "
                        "principal %r; sessions, history, and quotas are not isolated "
                        "between different people. Share this key only inside one "
                        "trust boundary.",
                        settings.api_principal_id,
                    )
            metadata_path, checkpoint_path = _session_database_paths(settings)
            storage = SQLiteStorage(metadata_path)
            registry = ChatSessionRegistry(storage=storage)
            checkpointer = SQLiteMemorySaver(checkpoint_path, enforce_ownership=True)
            quotas = _quota_manager_for_settings(settings)
            Principal(
                principal_id=settings.api_principal_id,
                tenant_id=settings.api_tenant_id or None,
            )
            initialize_chat_app_state(
                app,
                settings=settings,
                session_registry=registry,
                quota_manager=quotas,
            )
            app.state.chat_session_storage = storage
            app.state.chat_checkpointer = checkpointer
            restored = await asyncio.to_thread(
                _restore_persisted_sessions,
                registry,
                storage,
                settings,
                checkpointer,
            )
            extraction_runtime = build_extraction_runtime(
                settings,
                checkpointer=checkpointer,
                registry=registry,
                storage=storage,
            )
            app.state.extraction_runtime = extraction_runtime
            app.state.accepting_requests = True
            logger.info("Chat app ready with %d restored session(s)", restored)
        except Exception as exc:
            await cleanup()
            logger.error(
                "Failed to initialize chat application error_type=%s",
                type(exc).__name__[:128],
            )
            raise
        try:
            yield
        finally:
            # Publish non-readiness before stopping background work. Uvicorn
            # drains HTTP connections; owned resources have one shared bound.
            await cleanup()

    app = FastAPI(
        title="only Subscribers Chat API",
        description="Multi-turn chat API on top of the only Subscribers RAG engine",
        version="1.0.0",
        lifespan=lifespan,
    )
    # Reject oversized multipart bodies before UploadFile dependencies parse them.
    app.add_middleware(UploadBodyLimitMiddleware)
    # REFACTOR: Register typed RAG error responses for this app instance.
    register_error_handlers(app)
    cors_origins = (
        load_cors_allow_origins() if config_file is None else load_cors_allow_origins(config_file)
    )
    configure_cors(app, cors_origins)
    initialize_chat_app_state(app)

    # ---- static UI ------------------------------------------------------
    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", response_model=None)
    async def root() -> FileResponse | dict[str, str]:
        index = static_dir / "index.html"
        if index.exists():
            return FileResponse(index, media_type="text/html")
        return {"message": "only Subscribers Chat API - POST /chat to start"}

    @app.get("/health")
    async def health() -> JSONResponse:
        """Return dependency-free public liveness."""

        return liveness_response()

    @app.get("/ready")
    async def ready(request: Request) -> JSONResponse:
        """Return bounded readiness without dependency diagnostics."""

        return chat_readiness_response(request)

    @app.get(
        "/admin/health/dependencies",
        dependencies=[Depends(require_admin_api_key)],
    )
    async def dependency_health(request: Request) -> JSONResponse:
        """Return bounded chat dependency details to authenticated operators."""

        return chat_dependency_health_response(request)

    @app.get("/chat/config")
    async def chat_client_config(settings: SettingsDep) -> JSONResponse:
        """Return the browser-safe AMap client configuration only."""

        return JSONResponse(
            content=build_amap_client_config(settings),
            headers={"Cache-Control": "no-store"},
        )

    # Per-app limiter: the AMap proxy is unauthenticated by design (the
    # browser JS SDK cannot send Authorization headers), so abuse is bounded
    # per client IP instead of per principal.
    amap_rate_limiter = ClientRateLimiter(
        max_requests=AMAP_PROXY_RATE_LIMIT,
        window_seconds=AMAP_PROXY_RATE_WINDOW_SECONDS,
    )

    @app.get("/_AMapService/{proxied_path:path}", response_model=None)
    async def amap_service_proxy(
        proxied_path: str,
        request: Request,
        settings: SettingsDep,
    ) -> Response:
        """Forward one bounded request to AMap's fixed JS API service hosts.

        The browser JS SDK cannot authenticate, so each client IP is bounded
        by a sliding-window rate budget instead of an API key.
        """

        client_host = request.client.host if request.client else "unknown"
        if not amap_rate_limiter.allow(client_host):
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many AMap service requests."},
                headers={"Cache-Control": "no-store", "Retry-After": "60"},
            )
        try:
            result = await asyncio.to_thread(
                fetch_amap_proxy_response,
                proxied_path,
                request.query_params.multi_items(),
                security_code=settings.amap_js_security_code,
                timeout_seconds=settings.amap_api_timeout_seconds,
            )
        except AMapProxyError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": str(exc)},
                headers={"Cache-Control": "no-store"},
            )
        return Response(
            content=result.content,
            media_type=result.media_type,
            status_code=result.status_code,
            headers={"Cache-Control": "no-store"},
        )

    # ---- browser authentication -----------------------------------------
    @app.get("/chat/auth")
    async def chat_auth_status(request: Request) -> JSONResponse:
        expected_key = _configured_api_key(request)
        if not expected_key:
            return JSONResponse({"authentication_required": False, "authenticated": True})
        authenticated = is_valid_ui_auth_token(
            request.cookies.get(UI_AUTH_COOKIE_NAME, ""), expected_key
        )
        return JSONResponse(
            {"authentication_required": True, "authenticated": authenticated},
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/chat/auth")
    async def chat_auth_login(request: Request, payload: ChatAuthRequest) -> JSONResponse:
        expected_key = _configured_api_key(request)
        if not expected_key:
            return JSONResponse({"authentication_required": False, "authenticated": True})
        supplied_key = payload.api_key.strip()
        if not supplied_key or not hmac.compare_digest(supplied_key, expected_key):
            raise HTTPException(status_code=401, detail="Invalid API key.")
        response = JSONResponse({"authentication_required": True, "authenticated": True})
        response.set_cookie(
            key=UI_AUTH_COOKIE_NAME,
            value=build_ui_auth_token(expected_key),
            max_age=UI_AUTH_MAX_AGE_SECONDS,
            path="/",
            secure=ui_auth_cookie_is_secure(),
            httponly=True,
            samesite="lax",
        )
        return response

    @app.post("/chat/auth/logout")
    async def chat_auth_logout() -> JSONResponse:
        response = JSONResponse({"authenticated": False})
        response.delete_cookie(UI_AUTH_COOKIE_NAME, path="/")
        return response

    # ---- chat endpoints -------------------------------------------------
    @app.post(
        "/chat",
        response_model=StartChatResponse,
    )
    async def start_chat(
        request: StartChatRequest,
        settings: SettingsDep,
        sessions: SessionRegistryDep,
        graph_factory_lock: GraphFactoryLockDep,
        principal: PrincipalDep,
        quotas: QuotaManagerDep,
    ) -> StartChatResponse:
        service = _build_chat_application_service(
            settings=settings,
            sessions=sessions,
            graph_factory_lock=graph_factory_lock,
            checkpointer=getattr(app.state, "chat_checkpointer", None),
            extraction_runtime=getattr(app.state, "extraction_runtime", None),
            quotas=quotas,
        )
        result = await service.start(
            StartSessionRequest(
                urls=request.urls,
                web_search=request.web_search,
                seed_question=request.seed_question,
                principal=principal,
            )
        )
        return StartChatResponse(
            thread_id=result.thread_id,
            source_urls=list(result.source_urls),
            source_mode=result.source_mode,
            source_note=result.source_note,
        )

    @app.post(
        "/chat/{thread_id}/message",
        response_model=MessageResponse,
    )
    async def post_message(
        thread_id: str,
        request: MessageRequest,
        fastapi_request: Request,
        sessions: SessionRegistryDep,
        principal: PrincipalDep,
        quotas: QuotaManagerDep,
    ) -> MessageResponse:
        # Missing, ownerless, and unauthorized IDs deliberately share one 404.
        if sessions.get_owned(thread_id, principal) is None:
            raise ResourceNotFoundError("Resource not found.")
        # Sidebar label: the first user query of the thread wins; later turns
        # are no-ops inside set_title.
        sessions.set_title(thread_id, request.message)
        sessions.record_message(thread_id)
        settings = get_config(fastapi_request)
        service = _build_chat_application_service(
            settings=settings,
            sessions=sessions,
            graph_factory_lock=get_chat_graph_factory_lock(fastapi_request),
            checkpointer=getattr(fastapi_request.app.state, "chat_checkpointer", None),
            extraction_runtime=getattr(
                fastapi_request.app.state,
                "extraction_runtime",
                None,
            ),
            quotas=quotas,
        )
        result = await service.complete_turn(
            TurnRequest(
                thread_id=thread_id,
                message=request.message,
                principal=principal,
            )
        )
        return MessageResponse(
            thread_id=result.thread_id,
            answer=result.answer,
            error=result.error,
            artifacts=list(result.artifacts),
        )

    @app.post(
        "/chat/{thread_id}/message/stream",
    )
    async def post_message_stream(
        thread_id: str,
        request: MessageRequest,
        fastapi_request: Request,
        sessions: SessionRegistryDep,
        metrics: MetricsDep,
        principal: PrincipalDep,
        quotas: QuotaManagerDep,
        tokens: bool = True,
    ) -> StreamingResponse:
        # Authorization and quota acquisition happen before the HTTP stream
        # starts, while the lease itself remains held until iteration closes.
        if sessions.get_owned(thread_id, principal) is None:
            raise ResourceNotFoundError("Resource not found.")
        sessions.set_title(thread_id, request.message)
        sessions.record_message(thread_id)
        service = _build_chat_application_service(
            settings=get_config(fastapi_request),
            sessions=sessions,
            graph_factory_lock=get_chat_graph_factory_lock(fastapi_request),
            checkpointer=getattr(fastapi_request.app.state, "chat_checkpointer", None),
            extraction_runtime=getattr(
                fastapi_request.app.state,
                "extraction_runtime",
                None,
            ),
            metrics=metrics,
            quotas=quotas,
        )
        events = service.stream_turn(
            TurnRequest(
                thread_id=thread_id,
                message=request.message,
                stream_tokens=tokens,
                principal=principal,
            )
        )

        async def event_iter() -> AsyncIterator[str]:
            async for event in events:
                # SSE serialization belongs exclusively to this HTTP adapter.
                yield format_sse(event)

        return StreamingResponse(event_iter(), media_type="text/event-stream")

    @app.get(
        "/chat/{thread_id}/history",
        response_model=HistoryResponse,
    )
    async def get_history(
        thread_id: str,
        fastapi_request: Request,
        sessions: SessionRegistryDep,
        principal: PrincipalDep,
        quotas: QuotaManagerDep,
        purge_unsent: bool = False,
    ) -> HistoryResponse:
        if sessions.get_owned(thread_id, principal) is None:
            raise ResourceNotFoundError("Resource not found.")
        service = _build_chat_application_service(
            settings=get_config(fastapi_request),
            sessions=sessions,
            graph_factory_lock=get_chat_graph_factory_lock(fastapi_request),
            checkpointer=getattr(fastapi_request.app.state, "chat_checkpointer", None),
            extraction_runtime=getattr(
                fastapi_request.app.state,
                "extraction_runtime",
                None,
            ),
            quotas=quotas,
        )
        result = await service.history(
            thread_id,
            principal,
            purge_unsent_attachments=purge_unsent,
        )
        return HistoryResponse(
            thread_id=result.thread_id,
            turns=[
                HistoryTurn(
                    role=turn.role,
                    content=turn.content,
                    artifacts=list(turn.artifacts),
                    attachments=list(turn.attachments),
                )
                for turn in result.turns
            ],
            source_urls=list(result.source_urls),
            source_mode=result.source_mode,
        )

    @app.post(
        "/chat/{thread_id}/upload",
        response_model=UploadResponse,
    )
    async def upload_files(
        thread_id: str,
        fastapi_request: Request,
        sessions: SessionRegistryDep,
        principal: PrincipalDep,
        quotas: QuotaManagerDep,
        files: list[UploadFile] = File(...),  # noqa: B008 - FastAPI dependency default
    ) -> UploadResponse:
        session = sessions.get_owned(thread_id, principal)
        if session is None:
            raise ResourceNotFoundError("Resource not found.")

        settings = get_config(fastapi_request)
        max_files = int(getattr(settings, "upload_max_files", 10))
        if len(files) > max_files:
            for upload in files:
                await upload.close()
            remaining = await asyncio.to_thread(
                list_session_uploads_detailed,
                settings=settings,
                thread_id=thread_id,
            )
            return UploadResponse(
                thread_id=thread_id,
                files=[
                    UploadedFile(
                        filename=saved.filename,
                        relative_path=saved.relative_path,
                        size_bytes=saved.size_bytes,
                    )
                    for saved in remaining
                ],
                errors=[
                    f"Too many files in one upload batch ({len(files)}); "
                    f"limit is {max_files}."
                ],
            )
        # Propagate the metered request through all upload worker threads,
        # including optional indexing-time model calls.
        with quotas.acquire(principal), usage_scope(quotas, principal):
            # Keep upload work bounded so large batches do not exhaust the shared
            # worker pool. Per-name locks preserve deterministic overwrite order
            # when one multipart request contains duplicate filenames.
            semaphore = asyncio.Semaphore(min(4, max(1, len(files))))
            name_locks: dict[str, asyncio.Lock] = {}

            session_obj = sessions.get(thread_id)
            base_indexing = session_obj is not None and bool(
                getattr(session_obj.settings, "upload_indexing_enabled", False)
            )
            if base_indexing and session_obj is not None and not session_obj.isolated_chroma:
                # Uploads must never pollute the shared corpus: migrate this
                # defaults-mode session onto its isolated store once, before any
                # file in this batch is indexed.
                service = _build_chat_application_service(
                    settings=settings,
                    sessions=sessions,
                    graph_factory_lock=get_chat_graph_factory_lock(fastapi_request),
                    checkpointer=getattr(app.state, "chat_checkpointer", None),
                    extraction_runtime=getattr(app.state, "extraction_runtime", None),
                    quotas=quotas,
                )
                indexed_session = await service.migrate_to_isolated_store(
                    session_obj, principal
                )
                # Re-resolve: migration swapped the session's graph/settings in the
                # registry, so index against the updated object.
                session_obj = sessions.get(thread_id) or indexed_session

            async def process_upload(
                upload: UploadFile,
            ) -> tuple[UploadedFile | None, str | None]:
                name = upload.filename or "upload"
                lock_key = sanitize_filename(name).casefold() or name.casefold()
                name_lock = name_locks.setdefault(lock_key, asyncio.Lock())
                try:
                    async with semaphore, name_lock:
                        result = await asyncio.to_thread(
                            save_upload_stream,
                            settings=settings,
                            thread_id=thread_id,
                            filename=name,
                            stream=upload.file,
                        )
                except UploadError as exc:
                    return None, f"{name}: {exc}"
                except Exception as exc:
                    logger.warning("Upload failed for %s on thread %s: %s", name, thread_id, exc)
                    return None, f"{name}: could not process the file."
                finally:
                    await upload.close()

                indexed_error: str | None = None
                if base_indexing and session_obj is not None:
                    try:
                        await asyncio.to_thread(
                            index_saved_upload,
                            session=session_obj,
                            relative_path=result.relative_path,
                        )
                    except Exception as exc:
                        # The file itself saved fine; a parsing/embedding failure
                        # must not wipe it — report it so the client shows the file
                        # as readable-but-not-searchable.
                        logger.warning(
                            "Upload indexing failed for %s on thread %s: %s",
                            name,
                            thread_id,
                            exc,
                        )
                        indexed_error = (
                            f"{name}: saved, but could not index it for search ({exc})."
                        )

                uploaded = UploadedFile(
                    filename=result.filename,
                    relative_path=result.relative_path,
                    size_bytes=result.size_bytes,
                )
                logger.info(
                    "Stored upload %r (%d bytes) for thread %s at %s",
                    result.filename,
                    result.size_bytes,
                    thread_id,
                    result.relative_path,
                )
                return uploaded, indexed_error

            results = await asyncio.gather(*(process_upload(upload) for upload in files))
            errors = [error for _, error in results if error is not None]
            # Queue successful uploads as attachment snapshots for the next turn;
            # the turn's human message carries them into the checkpoint so history
            # can replay the file chips after a reload.
            uploaded_now = [uploaded for uploaded, error in results if uploaded is not None]
            if uploaded_now:
                session_obj = sessions.get(thread_id)
                if session_obj is not None:
                    session_obj.pending_turn_attachments.extend(
                        {
                            "filename": uploaded.filename,
                            "relative_path": uploaded.relative_path,
                            "size_bytes": uploaded.size_bytes,
                        }
                        for uploaded in uploaded_now
                    )
            # Return the session's full file list (filesystem = source of truth) so
            # the client can re-render the whole attachment strip. This mirrors the
            # DELETE endpoint: returning only this batch would wipe the chips from
            # earlier uploads, so only the newest file's chip would appear.
            remaining = await asyncio.to_thread(
                list_session_uploads_detailed,
                settings=settings,
                thread_id=thread_id,
            )
            return UploadResponse(
                thread_id=thread_id,
                files=[
                    UploadedFile(
                        filename=saved.filename,
                        relative_path=saved.relative_path,
                        size_bytes=saved.size_bytes,
                    )
                    for saved in remaining
                ],
                errors=errors,
            )

    @app.get(
        "/chat/{thread_id}/files/{filename}",
    )
    async def download_session_file(
        thread_id: str,
        filename: str,
        fastapi_request: Request,
        sessions: SessionRegistryDep,
        principal: PrincipalDep,
        quotas: QuotaManagerDep,
    ) -> FileResponse:
        """Serve one owned upload/artifact without disclosing foreign IDs."""

        if sessions.get_owned(thread_id, principal) is None:
            raise ResourceNotFoundError("Resource not found.")
        lease = quotas.acquire(principal)
        try:
            return _download_response(
                get_config(fastapi_request),
                thread_id,
                filename,
                on_close=lease.release,
            )
        except BaseException:
            lease.release()
            raise

    @app.delete(
        "/chat/{thread_id}/files/{filename}",
        response_model=UploadResponse,
    )
    async def delete_session_file(
        thread_id: str,
        filename: str,
        fastapi_request: Request,
        sessions: SessionRegistryDep,
        principal: PrincipalDep,
        quotas: QuotaManagerDep,
    ) -> UploadResponse:
        """Remove one owned upload so the model can no longer read it.

        Returns the session's remaining uploads so the UI can re-render the
        attachment strip from the server's source of truth.
        """

        session = sessions.get_owned(thread_id, principal)
        if session is None:
            raise ResourceNotFoundError("Resource not found.")

        settings = get_config(fastapi_request)
        lease = quotas.acquire(principal)
        try:
            try:
                await asyncio.to_thread(
                    delete_session_upload,
                    settings=settings,
                    thread_id=thread_id,
                    filename=filename,
                )
            except UploadError as exc:
                raise ResourceNotFoundError("Resource not found.") from exc
        finally:
            lease.release()

        logger.info(
            "Deleted upload %r for thread %s",
            filename,
            thread_id,
        )
        # Best-effort: drop this file's indexed chunks too so retrieval no
        # longer returns content the user just removed. Failure only logs —
        # the file itself is already gone.
        delete_target = sessions.get_owned(thread_id, principal)
        if delete_target is not None:
            try:
                relative = await asyncio.to_thread(
                    _relative_upload_path,
                    settings=settings,
                    thread_id=thread_id,
                    filename=filename,
                )
                await asyncio.to_thread(
                    delete_indexed_upload,
                    session=delete_target,
                    relative_path=relative,
                )
            except Exception as exc:
                logger.warning(
                    "Could not delete indexed chunks for %r on thread %s: %s",
                    filename,
                    thread_id,
                    exc,
                )
        # The upload-context SystemMessage from an earlier turn still sits in
        # the checkpoint and would keep listing the deleted file. Clearing the
        # announced set makes the remaining files look new again, so the next
        # turn re-emits a fresh, accurate note via _new_upload_context.
        session.announced_uploads.clear()
        remaining = await asyncio.to_thread(
            list_session_uploads_detailed,
            settings=settings,
            thread_id=thread_id,
        )
        return UploadResponse(
            thread_id=thread_id,
            files=[
                UploadedFile(
                    filename=saved.filename,
                    relative_path=saved.relative_path,
                    size_bytes=saved.size_bytes,
                )
                for saved in remaining
            ],
        )

    @app.get("/chat/sessions", response_model=SessionListResponse)
    async def list_chat_sessions(
        fastapi_request: Request,
        sessions: SessionRegistryDep,
        principal: PrincipalDep,
    ) -> SessionListResponse:
        """List sessions owned by the caller, most recently used first."""

        summaries = sessions.list_owned(principal)
        return SessionListResponse(
            thread_ids=[item.thread_id for item in summaries],
            sessions=[
                SessionSummaryItem(
                    thread_id=item.thread_id,
                    created_at=item.created_at,
                    last_accessed_at=item.last_accessed_at,
                    last_message_at=item.last_message_at,
                    source_mode=item.source_mode,
                    source_urls=list(item.source_urls),
                    title=item.title,
                )
                for item in summaries
            ],
            total=len(summaries),
        )

    @app.delete("/chat/{thread_id}")
    async def delete_chat(
        thread_id: str,
        fastapi_request: Request,
        sessions: SessionRegistryDep,
        principal: PrincipalDep,
        quotas: QuotaManagerDep,
    ) -> dict[str, str]:
        if sessions.get_owned(thread_id, principal) is None:
            raise ResourceNotFoundError("Resource not found.")
        service = _build_chat_application_service(
            settings=get_config(fastapi_request),
            sessions=sessions,
            graph_factory_lock=get_chat_graph_factory_lock(fastapi_request),
            checkpointer=getattr(fastapi_request.app.state, "chat_checkpointer", None),
            extraction_runtime=getattr(
                fastapi_request.app.state,
                "extraction_runtime",
                None,
            ),
            quotas=quotas,
        )
        result = await service.delete(thread_id, principal)
        return {"status": result.status, "thread_id": result.thread_id}

    @app.get("/metrics", dependencies=[Depends(require_admin_api_key)])
    async def metrics(metrics: MetricsDep) -> MetricsSnapshot:
        """Return in-process graph metrics to authenticated operators."""

        return metrics.snapshot()

    return app
