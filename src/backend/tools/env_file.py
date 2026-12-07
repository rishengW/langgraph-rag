from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from ._files import FileAccessError, resolve_safe_path

if TYPE_CHECKING:
    from src.config import Settings

# Compound suffixes are matched against the full filename by resolve_safe_path.
# Exact ".env" and ".env.local" names remain blocked by the shared protected-
# name policy even though they are listed as supported env-style formats.
_SUFFIXES = (".env", ".env.local", ".env.example")
# Cap returned characters so a large file does not blow up the LLM context.
_MAX_CHARS = 20_000


class EnvFileInput(BaseModel):
    """Input schema for the .env file reader."""

    path: str = Field(
        ...,
        min_length=1,
        description=(
            "Path to a .env-style file (.env, .env.local, .env.example), "
            "relative to the configured file-read root directory. This also "
            "covers files uploaded to the current chat session (under "
            "chat_uploads/<thread-id>/)."
        ),
    )
    max_chars: int = Field(
        default=_MAX_CHARS,
        ge=1,
        le=200_000,
        description="Maximum characters of file content to return.",
    )


def build_env_file_tool(
    settings: Settings,
) -> BaseTool:
    """Create a .env file reader confined to the file-read root."""

    root = Path(settings.file_read_root)
    max_bytes = settings.file_read_max_bytes

    def _run_env_file(path: str, max_chars: int = _MAX_CHARS) -> str:
        return read_env_file(
            path,
            root=root,
            max_bytes=max_bytes,
            max_chars=max_chars,
        )

    return StructuredTool.from_function(
        func=_run_env_file,
        name="read_env_file",
        description=(
            "Read the raw contents of a .env-style file (.env, "
            ".env.local, .env.example) from the local document directory "
            "(including files uploaded to the current chat session). "
            "Returns the raw text (possibly truncated). Exact .env and .env.local "
            "names remain protected. Warning: env-style files may contain secrets "
            "such as API keys; do not echo values the user has not asked about."
        ),
        args_schema=EnvFileInput,
    )


def read_env_file(
    path: str,
    *,
    root: Path,
    max_bytes: int,
    max_chars: int = _MAX_CHARS,
) -> str:
    try:
        resolved = resolve_safe_path(
            path,
            root=root,
            expected_suffixes=_SUFFIXES,
            max_bytes=max_bytes,
        )
    except FileAccessError as exc:
        return f"Could not read .env file: {exc}"

    try:
        from ._file_cache import PARSED_FILE_CACHE

        # .env shares the UTF-8 text parser key, so identical uploaded
        # content is decoded only once even when reached through either tool.
        text = PARSED_FILE_CACHE.get_or_compute(
            resolved,
            parser_key="utf8-text-v1",
            loader=lambda: resolved.read_text(encoding="utf-8", errors="replace"),
        )
    except OSError as exc:
        return f"Could not read .env file {resolved.name!r}: {exc}"

    limit = max(1, int(max_chars))
    truncated = len(text) > limit
    body = text[:limit]
    header = f"Contents of {resolved.name} ({len(text):,} chars):"
    if truncated:
        header = f"Contents of {resolved.name} (showing first {limit:,} of {len(text):,} chars):"
    return f"{header}\n\n{body}"


__all__ = [
    "EnvFileInput",
    "build_env_file_tool",
    "read_env_file",
]
