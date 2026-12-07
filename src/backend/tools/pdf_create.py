"""Session-scoped PDF creation from bounded structured text content."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import quote

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field, model_validator

if TYPE_CHECKING:
    from src.config import Settings

logger = logging.getLogger(__name__)

PDF_MIME_TYPE = "application/pdf"
_THREAD_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_BLOCKS = 200
_MAX_ITEMS = 100
_MAX_ROWS = 200
_MAX_COLUMNS = 12
_MAX_TEXT_CHARS = 200_000
_MAX_OUTPUT_VARIANTS = 100


class PdfCreateError(Exception):
    """Raised when a PDF cannot be created or validated safely."""


@dataclass(frozen=True)
class PdfCreateResult:
    content: str
    artifact: dict[str, object] | None = None


class PdfContentBlock(BaseModel):
    """One structured block in a newly created PDF document."""

    kind: Literal[
        "heading",
        "paragraph",
        "bullet_list",
        "numbered_list",
        "table",
        "page_break",
    ]
    text: str | None = Field(default=None, max_length=10_000)
    level: int = Field(default=1, ge=1, le=3)
    items: list[str] | None = Field(default=None, max_length=_MAX_ITEMS)
    rows: list[list[str]] | None = Field(default=None, max_length=_MAX_ROWS)
    has_header: bool = True

    @model_validator(mode="after")
    def _check_shape(self) -> PdfContentBlock:
        if self.kind in {"heading", "paragraph"}:
            if not (self.text or "").strip():
                raise ValueError(f"{self.kind} requires non-empty text.")
            if self.items is not None or self.rows is not None:
                raise ValueError(f"{self.kind} does not accept items or rows.")
        elif self.kind in {"bullet_list", "numbered_list"}:
            if not self.items or any(not item.strip() for item in self.items):
                raise ValueError(f"{self.kind} requires non-empty items.")
            if self.text is not None or self.rows is not None:
                raise ValueError(f"{self.kind} does not accept text or rows.")
        elif self.kind == "table":
            if not self.rows:
                raise ValueError("table requires at least one row.")
            columns = len(self.rows[0])
            if not 1 <= columns <= _MAX_COLUMNS:
                raise ValueError(f"table rows must contain 1-{_MAX_COLUMNS} columns.")
            if any(len(row) != columns for row in self.rows):
                raise ValueError("every table row must have the same number of columns.")
            if self.text is not None or self.items is not None:
                raise ValueError("table does not accept text or items.")
        elif self.text is not None or self.items is not None or self.rows is not None:
            raise ValueError("page_break does not accept text, items, or rows.")
        return self


class PdfCreateInput(BaseModel):
    """Input schema for creating a PDF from text, lists, and simple tables."""

    filename: str = Field(..., min_length=1, max_length=200)
    title: str | None = Field(default=None, max_length=500)
    subtitle: str | None = Field(default=None, max_length=1_000)
    author: str | None = Field(default=None, max_length=200)
    blocks: list[PdfContentBlock] = Field(..., min_length=1, max_length=_MAX_BLOCKS)

    @model_validator(mode="after")
    def _check_text(self) -> PdfCreateInput:
        values = [self.title or "", self.subtitle or "", self.author or ""]
        for block in self.blocks:
            values.append(block.text or "")
            values.extend(block.items or [])
            values.extend(cell for row in (block.rows or []) for cell in row)
        if sum(map(len, values)) > _MAX_TEXT_CHARS:
            raise ValueError(f"document content exceeds {_MAX_TEXT_CHARS:,} characters.")
        for value in values:
            if any(ord(character) < 32 and character not in "\t\r\n" for character in value) or any(
                ord(character) in {0x7F, 0xFFFE, 0xFFFF} for character in value
            ):
                raise ValueError("document text contains unsupported control characters.")
        return self


def build_pdf_create_tools(
    settings: Settings, *, session_root: Path | None = None, thread_id: str = ""
) -> list[BaseTool]:
    """Create the PDF tool only for an enabled, valid chat-session scope."""

    if not (settings.file_read_enabled and settings.pdf_edit_enabled):
        return []
    if session_root is None or not _THREAD_ID_PATTERN.fullmatch(thread_id):
        return []

    def _run_create(
        filename: str,
        blocks: list[PdfContentBlock],
        title: str | None = None,
        subtitle: str | None = None,
        author: str | None = None,
    ) -> tuple[str, dict[str, object] | None]:
        result = create_pdf_document(
            filename,
            blocks=blocks,
            session_root=session_root,
            file_root=Path(settings.file_read_root),
            max_bytes=settings.file_read_max_bytes,
            thread_id=thread_id,
            font_path=settings.pdf_font_path,
            title=title,
            subtitle=subtitle,
            author=author,
        )
        return result.content, result.artifact

    return [
        StructuredTool.from_function(
            func=_run_create,
            name="create_pdf_document",
            description=(
                "Create a new PDF from structured headings, paragraphs, bullet or "
                "numbered lists, simple tables, and page breaks in the current chat "
                "session. Supports Chinese text when a suitable system font is "
                "available. Existing files are never overwritten. Use only when the "
                "user explicitly asks to create a PDF. This is not a DOCX-to-PDF "
                "converter or an editor for existing PDF body text."
            ),
            args_schema=PdfCreateInput,
            response_format="content_and_artifact",
        )
    ]


def create_pdf_document(
    filename: str,
    *,
    blocks: list[PdfContentBlock],
    session_root: Path,
    file_root: Path,
    max_bytes: int,
    thread_id: str = "",
    font_path: str = "",
    title: str | None = None,
    subtitle: str | None = None,
    author: str | None = None,
) -> PdfCreateResult:
    """Create, validate, and atomically publish one session-scoped PDF."""

    try:
        request = PdfCreateInput(
            filename=filename,
            title=title,
            subtitle=subtitle,
            author=author,
            blocks=blocks,
        )
        if not _THREAD_ID_PATTERN.fullmatch(thread_id):
            raise PdfCreateError("a valid chat thread is required to create a PDF.")
        directory = _prepare_session_directory(session_root, file_root, thread_id)
        target = _reserve_output_path(directory, _creation_stem(request.filename))
        published = _write_pdf(request, target=target, max_bytes=max_bytes, font_path=font_path)
        size = published.stat().st_size
    except (OSError, ValueError, PdfCreateError) as exc:
        logger.info("pdf_create failed: thread=%s reason=%s", thread_id, type(exc).__name__)
        return PdfCreateResult(content=f"Could not create PDF document: {exc}")

    return PdfCreateResult(
        content=(
            f"Created {published.name} in this chat session with "
            f"{len(request.blocks)} content block(s). The PDF is available to download."
        ),
        artifact={
            "type": "file",
            "version": 1,
            "kind": "download",
            "provider": "chat_upload",
            "threadId": thread_id,
            "filename": published.name,
            "mimeType": PDF_MIME_TYPE,
            "sizeBytes": size,
            "url": f"/chat/{quote(thread_id, safe='')}/files/{quote(published.name, safe='')}",
        },
    )


def _prepare_session_directory(session_root: Path, file_root: Path, thread_id: str) -> Path:
    """Require exactly this thread's canonical upload directory, without links."""

    try:
        # Resolve only the trusted root. Resolving the thread path as well would
        # make a symlink and its target compare equal and defeat the check below.
        expected = file_root.expanduser().resolve() / "chat_uploads" / thread_id
        directory = Path(os.path.abspath(session_root.expanduser()))
    except OSError as exc:
        raise PdfCreateError("could not resolve the session output directory.") from exc
    if os.path.normcase(directory) != os.path.normcase(expected):
        raise PdfCreateError("the output directory does not match the current chat session.")
    try:
        if directory.exists() and os.path.normcase(directory.resolve()) != os.path.normcase(
            expected
        ):
            raise PdfCreateError("the session output path is not a safe directory.")
        directory.mkdir(parents=True, exist_ok=True)
        resolved = directory.resolve()
    except OSError as exc:
        raise PdfCreateError("could not prepare the session output directory.") from exc
    # Check again after creation to catch a link introduced concurrently.
    if os.path.normcase(resolved) != os.path.normcase(expected) or not directory.is_dir():
        raise PdfCreateError("the session output path is not a safe directory.")
    return directory


def _creation_stem(filename: str) -> str:
    """Return a non-hidden ASCII basename, preserving a hash for CJK names."""

    requested = Path(str(filename or "")).name
    if requested.lower().endswith(".pdf"):
        requested = requested[:-4]
    cleaned = _SAFE_NAME.sub("_", requested.strip()).strip("._")[:150]
    if cleaned:
        return cleaned
    # A fully non-ASCII name used to collapse to an unhelpful/hidden name.
    # Keep a deterministic, readable fallback without broadening download rules.
    digest = hashlib.sha256(requested.strip().encode("utf-8")).hexdigest()[:10]
    if not requested.strip():
        raise PdfCreateError("a usable .pdf filename is required.")
    return f"document-{digest}"


def _reserve_output_path(directory: Path, stem: str) -> Path:
    for variant in range(1, _MAX_OUTPUT_VARIANTS + 1):
        candidate = directory / (f"{stem}.pdf" if variant == 1 else f"{stem}-{variant}.pdf")
        try:
            candidate.touch(exist_ok=False)
            return candidate
        except FileExistsError:
            continue
        except OSError as exc:
            raise PdfCreateError(f"could not create the output file: {exc}") from exc
    raise PdfCreateError(f"too many files named {stem!r} already exist in this session.")


def _write_pdf(
    request: PdfCreateInput, *, target: Path, max_bytes: int, font_path: str = ""
) -> Path:
    temp_path: Path | None = None
    try:
        from pypdf import PdfReader
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            PageBreak,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )

        font_name = _register_unicode_font(
            required=_requires_unicode_font(request), font_path=font_path
        )
        styles = getSampleStyleSheet()
        normal = ParagraphStyle(
            "PdfNormal",
            parent=styles["BodyText"],
            fontName=font_name,
            fontSize=10.5,
            leading=16,
            textColor=colors.HexColor("#202124"),
            alignment=TA_LEFT,
            spaceAfter=6,
        )
        story: list[object] = []
        if request.title and request.title.strip():
            title_style = _text_style(styles["Title"], font_name, 22, 28)
            story.append(Paragraph(_escape(request.title), title_style))
            story.append(Spacer(1, 4 * mm))
        if request.subtitle and request.subtitle.strip():
            subtitle_style = _text_style(styles["Normal"], font_name, 11, 16)
            story.append(Paragraph(_escape(request.subtitle), subtitle_style))
            story.append(Spacer(1, 6 * mm))

        for block in request.blocks:
            if block.kind == "page_break":
                story.append(PageBreak())
            elif block.kind in {"heading", "paragraph"}:
                style = normal
                if block.kind == "heading":
                    sizes = {1: 16, 2: 13, 3: 11}
                    style = _text_style(
                        styles["Normal"],
                        font_name,
                        sizes[block.level],
                        sizes[block.level] + 5,
                    )
                    style.textColor = colors.HexColor("#1F4D78")
                    style.spaceBefore = 10
                    style.spaceAfter = 6
                story.append(Paragraph(_escape(block.text or ""), style))
            elif block.kind in {"bullet_list", "numbered_list"}:
                for index, item in enumerate(block.items or [], start=1):
                    marker = "&bull;" if block.kind == "bullet_list" else f"{index}."
                    story.append(Paragraph(f"{marker} {_escape(item)}", normal))
            else:
                rows = [
                    [Paragraph(_escape(cell) or "&nbsp;", normal) for cell in row]
                    for row in block.rows or []
                ]
                table = Table(
                    rows,
                    colWidths=_column_widths(rows),
                    repeatRows=1 if block.has_header else 0,
                    hAlign="LEFT",
                )
                commands: list[tuple[object, ...]] = [
                    ("FONTNAME", (0, 0), (-1, -1), font_name),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C2CC")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
                if block.has_header:
                    commands.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF1F8")))
                table.setStyle(TableStyle(commands))
                story.extend([table, Spacer(1, 4 * mm)])

        handle, temp_name = tempfile.mkstemp(
            prefix=".pdf_create-", suffix=".pdf.tmp", dir=target.parent
        )
        os.close(handle)
        temp_path = Path(temp_name)
        document = SimpleDocTemplate(
            str(temp_path),
            pagesize=A4,
            rightMargin=20 * mm,
            leftMargin=20 * mm,
            topMargin=20 * mm,
            bottomMargin=20 * mm,
            title=(request.title or "PDF document").strip(),
            author=(request.author or "").strip(),
        )
        document.build(story)
        size = temp_path.stat().st_size
        if size > max_bytes:
            raise PdfCreateError(f"the new PDF is too large ({size:,} bytes; limit {max_bytes:,}).")
        with temp_path.open("rb") as stream:
            reader = PdfReader(stream, strict=True)
            if not reader.pages:
                raise PdfCreateError("the generated PDF has no pages.")
            _ = reader.pages[0].extract_text()
        os.replace(temp_path, target)
        return target
    except Exception as exc:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        if isinstance(exc, PdfCreateError):
            raise
        if isinstance(exc, ImportError):
            raise PdfCreateError("PDF creation requires reportlab and pypdf.") from exc
        raise PdfCreateError(f"could not save or validate the new PDF: {exc}") from exc


def _text_style(parent: object, font_name: str, size: int, leading: int) -> object:
    from reportlab.lib.styles import ParagraphStyle

    return ParagraphStyle(
        f"Pdf{font_name}{size}{leading}",
        parent=parent,
        fontName=font_name,
        fontSize=size,
        leading=leading,
        spaceAfter=6,
    )


def _requires_unicode_font(request: PdfCreateInput) -> bool:
    values = [request.title or "", request.subtitle or "", request.author or ""]
    for block in request.blocks:
        values.append(block.text or "")
        values.extend(block.items or [])
        values.extend(cell for row in (block.rows or []) for cell in row)
    return any(ord(character) > 127 for value in values for character in value)


def _column_widths(rows: list[list[object]]) -> list[float]:
    """Fit simple tables within A4 instead of overflowing long unbroken text."""

    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm

    count = max(1, len(rows[0]) if rows else 1)
    return [(A4[0] - 40 * mm) / count] * count


def _register_unicode_font(*, required: bool = True, font_path: str = "") -> str:
    """Register the configured font, or a known system font with a safe fallback."""

    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    configured = (font_path or os.getenv("PDF_FONT_PATH", "")).strip()
    if configured:
        candidates = (Path(configured),)
    else:
        candidates = (
            Path("C:/Windows/Fonts/msyh.ttc"),
            Path("C:/Windows/Fonts/simhei.ttf"),
            Path("C:/Windows/Fonts/simsun.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
            Path("/System/Library/Fonts/PingFang.ttc"),
        )
    for path in candidates:
        if not path.is_file():
            continue
        try:
            pdfmetrics.registerFont(TTFont("ChatPdfUnicode", str(path), subfontIndex=0))
            return "ChatPdfUnicode"
        except Exception:
            continue
    if not required:
        return "Helvetica"
    raise PdfCreateError(
        "no supported Unicode font was found. Set PDF_FONT_PATH or install Noto "
        "Sans CJK, Microsoft YaHei, SimHei, SimSun, WenQuanYi Zen Hei, or PingFang "
        "to create PDFs with Chinese text."
    )


def _escape(value: str) -> str:
    from xml.sax.saxutils import escape

    return escape(value.strip()).replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br/>")


__all__ = [
    "PDF_MIME_TYPE",
    "PdfContentBlock",
    "PdfCreateError",
    "PdfCreateInput",
    "PdfCreateResult",
    "build_pdf_create_tools",
    "create_pdf_document",
]
