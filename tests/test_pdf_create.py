"""Tests for session-scoped structured PDF creation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pypdf import PdfReader

from src.backend.graph.artifacts import normalize_file_artifact
from src.backend.mcp.providers import SessionEditingToolProvider
from src.backend.tools.pdf_create import (
    PdfContentBlock,
    PdfCreateError,
    PdfCreateInput,
    _column_widths,
    build_pdf_create_tools,
    create_pdf_document,
)


def _blocks() -> list[PdfContentBlock]:
    return [
        PdfContentBlock(kind="heading", text="部署建议", level=1),
        PdfContentBlock(
            kind="paragraph",
            text="支持中文、English 以及特殊字符 <tag> & symbols。",
        ),
        PdfContentBlock(kind="bullet_list", items=["第一项", "Second item"]),
        PdfContentBlock(kind="numbered_list", items=["步骤一", "步骤二"]),
        PdfContentBlock(
            kind="table",
            rows=[["索引", "内存"], ["HNSW", "较高"], ["DISKANN", "较低"]],
        ),
        PdfContentBlock(kind="page_break"),
        PdfContentBlock(kind="paragraph", text="第二页内容"),
    ]


def test_create_pdf_document_generates_valid_unicode_pdf_and_download(tmp_path: Path) -> None:
    session_root = tmp_path / "chat_uploads" / "thread-a"

    result = create_pdf_document(
        "技术报告",
        title="Milvus 评估",
        subtitle="本地测试",
        author="测试作者",
        blocks=_blocks(),
        session_root=session_root,
        file_root=tmp_path,
        max_bytes=5_000_000,
        thread_id="thread-a",
    )

    assert result.artifact is not None
    assert isinstance(result.artifact["filename"], str)
    path = session_root / result.artifact["filename"]
    assert path.name.startswith("document-")
    assert path.suffix == ".pdf"
    assert not path.name.startswith(".")
    assert path.is_file()
    assert path.read_bytes().startswith(b"%PDF-")
    assert result.artifact["filename"] == path.name
    assert result.artifact["mimeType"] == "application/pdf"
    assert result.artifact["sizeBytes"] == path.stat().st_size
    assert result.artifact["url"] == f"/chat/thread-a/files/{path.name}"

    reader = PdfReader(path)
    assert len(reader.pages) == 2
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "Milvus 评估" in text
    assert "部署建议" in text
    assert "支持中文" in text
    assert "HNSW" in text
    assert "第二页内容" in text
    assert "<tag>" in text
    assert reader.metadata is not None
    assert reader.metadata.title == "Milvus 评估"


def test_create_pdf_document_adds_pdf_suffix_and_never_overwrites(tmp_path: Path) -> None:
    session_root = tmp_path / "chat_uploads" / "thread-a"
    session_root.mkdir(parents=True)
    original = session_root / "report.pdf"
    original.write_bytes(b"original bytes")

    first = create_pdf_document(
        "report.pdf",
        blocks=[PdfContentBlock(kind="paragraph", text="new content")],
        session_root=session_root,
        file_root=tmp_path,
        max_bytes=5_000_000,
        thread_id="thread-a",
    )
    second = create_pdf_document(
        "report",
        blocks=[PdfContentBlock(kind="paragraph", text="another copy")],
        session_root=session_root,
        file_root=tmp_path,
        max_bytes=5_000_000,
        thread_id="thread-a",
    )

    assert first.artifact is not None
    assert second.artifact is not None
    assert first.artifact["filename"] == "report-2.pdf"
    assert second.artifact["filename"] == "report-3.pdf"
    assert original.read_bytes() == b"original bytes"


def test_create_pdf_document_refuses_output_outside_file_root(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    result = create_pdf_document(
        "escape.pdf",
        blocks=[PdfContentBlock(kind="paragraph", text="content")],
        session_root=outside,
        file_root=tmp_path / "files",
        max_bytes=5_000_000,
        thread_id="thread-a",
    )

    assert result.artifact is None
    assert "does not match the current chat session" in result.content
    assert not outside.exists()


def test_create_pdf_document_refuses_mismatched_thread_directory(tmp_path: Path) -> None:
    result = create_pdf_document(
        "cross-session.pdf",
        blocks=[PdfContentBlock(kind="paragraph", text="content")],
        session_root=tmp_path / "chat_uploads" / "thread-b",
        file_root=tmp_path,
        max_bytes=5_000_000,
        thread_id="thread-a",
    )

    assert result.artifact is None
    assert "does not match the current chat session" in result.content
    assert not (tmp_path / "chat_uploads" / "thread-b").exists()


def test_create_pdf_document_refuses_symlinked_session_directory(tmp_path: Path) -> None:
    if not hasattr(Path, "symlink_to"):
        pytest.skip("symlinks are unavailable")
    target = tmp_path / "chat_uploads" / "thread-b"
    target.mkdir(parents=True)
    link = tmp_path / "chat_uploads" / "thread-a"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"cannot create directory symlink: {exc}")

    result = create_pdf_document(
        "escape.pdf",
        blocks=[PdfContentBlock(kind="paragraph", text="content")],
        session_root=link,
        file_root=tmp_path,
        max_bytes=5_000_000,
        thread_id="thread-a",
    )

    assert result.artifact is None
    assert "does not match the current chat session" in result.content
    assert list(target.iterdir()) == []


@pytest.mark.parametrize("max_bytes", [1, 100])
def test_create_pdf_document_size_limit_cleans_reserved_and_temporary_files(
    tmp_path: Path, max_bytes: int
) -> None:
    session_root = tmp_path / "chat_uploads" / "thread-a"
    result = create_pdf_document(
        "too-large.pdf",
        blocks=_blocks(),
        session_root=session_root,
        file_root=tmp_path,
        max_bytes=max_bytes,
        thread_id="thread-a",
    )

    assert result.artifact is None
    assert "too large" in result.content
    assert list(session_root.iterdir()) == []


def test_create_pdf_document_font_failure_also_cleans_reserved_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_root = tmp_path / "chat_uploads" / "thread-a"
    monkeypatch.setattr(
        "src.backend.tools.pdf_create._register_unicode_font",
        lambda **_kwargs: (_ for _ in ()).throw(PdfCreateError("font unavailable")),
    )

    result = create_pdf_document(
        "no-font.pdf",
        blocks=[PdfContentBlock(kind="paragraph", text="content")],
        session_root=session_root,
        file_root=tmp_path,
        max_bytes=5_000_000,
        thread_id="thread-a",
    )

    assert result.artifact is None
    assert "font unavailable" in result.content
    assert list(session_root.iterdir()) == []


def test_ascii_pdf_can_fall_back_to_helvetica_without_system_font(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_is_file = Path.is_file

    def no_system_fonts(path: Path) -> bool:
        if path.suffix.lower() in {".pdf", ".tmp"}:
            return original_is_file(path)
        return False

    monkeypatch.delenv("PDF_FONT_PATH", raising=False)
    monkeypatch.setattr(Path, "is_file", no_system_fonts)
    session_root = tmp_path / "chat_uploads" / "thread-a"

    result = create_pdf_document(
        "english.pdf",
        blocks=[PdfContentBlock(kind="paragraph", text="English only")],
        session_root=session_root,
        file_root=tmp_path,
        max_bytes=5_000_000,
        thread_id="thread-a",
    )

    assert result.artifact is not None
    assert (session_root / "english.pdf").is_file()


def test_pdf_create_tool_registration_requires_enabled_session_scope(isolated_settings) -> None:
    settings = isolated_settings(file_read_enabled=True, pdf_edit_enabled=True)
    session_root = Path(settings.file_read_root) / "chat_uploads" / "thread-a"

    assert build_pdf_create_tools(settings, session_root=None, thread_id="thread-a") == []
    assert build_pdf_create_tools(settings, session_root=session_root, thread_id="") == []
    assert (
        build_pdf_create_tools(
            isolated_settings(file_read_enabled=False, pdf_edit_enabled=True),
            session_root=session_root,
            thread_id="thread-a",
        )
        == []
    )

    tools = build_pdf_create_tools(settings, session_root=session_root, thread_id="thread-a")
    assert [tool.name for tool in tools] == ["create_pdf_document"]
    assert "not a DOCX-to-PDF converter" in tools[0].description

    provider = SessionEditingToolProvider(settings, session_root=session_root, thread_id="thread-a")
    names = {tool.name for tool in provider.tools()}
    assert "create_pdf_document" in names
    assert "edit_pdf_document" in names


def test_created_pdf_artifact_is_accepted_by_graph_transport(tmp_path: Path) -> None:
    session_root = tmp_path / "chat_uploads" / "thread-a"
    result = create_pdf_document(
        "report.pdf",
        blocks=[PdfContentBlock(kind="paragraph", text="Content")],
        session_root=session_root,
        file_root=tmp_path,
        max_bytes=5_000_000,
        thread_id="thread-a",
    )

    assert result.artifact is not None
    artifact = normalize_file_artifact(result.artifact, tool_call_id="tool-call-1")
    assert artifact is not None
    assert artifact["url"] == result.artifact["url"]
    assert artifact["mimeType"] == "application/pdf"
    assert artifact["tool_call_id"] == "tool-call-1"


def test_column_widths_fit_page_for_maximum_column_table() -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm

    widths = _column_widths([[str(index) for index in range(12)]])

    assert len(widths) == 12
    assert sum(widths) == pytest.approx(A4[0] - 40 * mm)
    assert all(width > 0 for width in widths)


def test_pdf_create_tool_invocation_returns_pdf_artifact(isolated_settings) -> None:
    settings = isolated_settings(file_read_enabled=True, pdf_edit_enabled=True)
    session_root = Path(settings.file_read_root) / "chat_uploads" / "thread-a"
    tool = build_pdf_create_tools(settings, session_root=session_root, thread_id="thread-a")[0]

    content = tool.invoke(
        {
            "filename": "tool-call.pdf",
            "title": "Tool call",
            "blocks": [{"kind": "paragraph", "text": "Created through tool"}],
        }
    )

    assert "available to download" in content
    # The underlying callable returns content plus the artifact envelope; the
    # graph transport wraps it in a ToolMessage with its tool_call_id.
    _content, artifact = tool.func(
        filename="tool-call-2.pdf",
        title="Tool call",
        blocks=[PdfContentBlock(kind="paragraph", text="Created through tool")],
    )
    assert artifact["mimeType"] == "application/pdf"
    assert (session_root / "tool-call-2.pdf").is_file()


def test_pdf_create_input_rejects_invalid_shapes_and_control_characters() -> None:
    with pytest.raises(ValueError, match="non-empty text"):
        PdfContentBlock(kind="paragraph", text="  ")
    with pytest.raises(ValueError, match="same number of columns"):
        PdfContentBlock(kind="table", rows=[["a", "b"], ["only-one"]])
    with pytest.raises(ValueError, match="control characters"):
        PdfCreateInput(
            filename="bad.pdf",
            blocks=[PdfContentBlock(kind="paragraph", text="bad\x00text")],
        )
    with pytest.raises(ValueError, match="does not accept text, items, or rows"):
        PdfContentBlock(kind="page_break", text="unexpected")
    with pytest.raises(ValueError, match="does not accept items or rows"):
        PdfContentBlock(kind="paragraph", text="text", items=["unexpected"])
