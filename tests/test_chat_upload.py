from __future__ import annotations

import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from src.backend.graph.artifacts import normalize_file_artifact
from src.backend.tools import build_text_file_tool, build_word_tool
from src.backend.tools.excel_edit import XLSX_MIME_TYPE, ExcelEditOperation, edit_excel
from src.backend.tools.pdf_create import PdfContentBlock, create_pdf_document
from src.backend.tools.text_edit import TextEditOperation, create_text_file, edit_text_file
from src.backend.tools.word_edit import WordEditOperation, edit_word_document
from src.frontend.chat import api as chat_api
from src.frontend.chat.uploads import build_upload_context_note

_DOCX_DOCUMENT_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<w:document xmlns:w="http://schemas.openxmlformats.org/'
    'wordprocessingml/2006/main"><w:body>'
    "<w:p><w:r><w:t>Quarterly revenue rose 12 percent.</w:t></w:r></w:p>"
    "</w:body></w:document>"
)


def _docx_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", _DOCX_DOCUMENT_XML)
    return buffer.getvalue()


def _pptx_bytes() -> bytes:
    pptx = pytest.importorskip("pptx")
    buffer = io.BytesIO()
    presentation = pptx.Presentation()
    presentation.slides.add_slide(presentation.slide_layouts[6])
    presentation.save(buffer)
    return buffer.getvalue()


class _FakeGraph:
    def __init__(self) -> None:
        self.messages: list = []

    def get_state(self, config):
        return SimpleNamespace(values={"messages": list(self.messages)})

    def invoke(self, inputs, config):
        self.messages.extend(inputs["messages"])
        self.messages.append(AIMessage(content="ok"))
        return {"messages": list(self.messages)}


def _client(
    monkeypatch,
    isolated_settings,
    tmp_path: Path,
    *,
    word_edit_enabled: bool = False,
    text_edit_enabled: bool = False,
    pdf_edit_enabled: bool = False,
    powerpoint_edit_enabled: bool = False,
    excel_edit_enabled: bool = False,
):
    settings = isolated_settings(
        source_urls=["https://chat-default.test"],
        web_search_enabled=False,
        file_read_enabled=True,
        word_edit_enabled=word_edit_enabled,
        text_edit_enabled=text_edit_enabled,
        pdf_edit_enabled=pdf_edit_enabled,
        powerpoint_edit_enabled=powerpoint_edit_enabled,
        excel_edit_enabled=excel_edit_enabled,
        file_read_root=str(tmp_path / "files"),
        file_read_max_bytes=1_000_000,
    )
    monkeypatch.setattr(chat_api, "load_settings", lambda: settings)
    monkeypatch.setattr(
        chat_api,
        "build_chat_graph",
        lambda *args, **kwargs: _FakeGraph(),
    )
    return TestClient(chat_api.create_app()), settings


def _start_thread(client: TestClient) -> str:
    start = client.post("/chat", json={"web_search": False})
    assert start.status_code == 200
    return start.json()["thread_id"]


def test_upload_context_advertises_text_editing_only_when_enabled():
    path = "chat_uploads/thread-a/notes.txt"

    read_only = build_upload_context_note([path])
    editable = build_upload_context_note([path], text_edit_enabled=True)

    assert "inspect_text_file" not in read_only
    assert "edit_text_file" not in read_only
    assert "inspect_word_document" not in editable
    assert "create_text_file" in editable
    assert "inspect_text_file" in editable
    assert "edit_text_file" in editable
    assert "explicitly asks" in editable
    assert "expected_text" in editable
    assert "never overwrite an existing file" in editable


def test_upload_context_advertises_typescript_editing_only_when_enabled():
    path = "chat_uploads/thread-a/app.ts"

    read_only = build_upload_context_note([path])
    editable = build_upload_context_note([path], typescript_edit_enabled=True)

    assert "inspect_typescript_file" not in read_only
    assert "edit_typescript_file" not in read_only
    assert "create_typescript_file" in editable
    assert "inspect_typescript_file" in editable
    assert "edit_typescript_file" in editable
    assert "expected_text" in editable
    assert "never overwrite an existing file" in editable


def test_upload_context_advertises_new_language_editing_only_when_enabled():
    path = "chat_uploads/thread-a/data.json"

    read_only = build_upload_context_note([path])
    editable = build_upload_context_note(
        [path],
        json_edit_enabled=True,
        jsonl_edit_enabled=True,
        r_edit_enabled=True,
        rust_edit_enabled=True,
        go_edit_enabled=True,
        sql_edit_enabled=True,
        php_edit_enabled=True,
        ruby_edit_enabled=True,
        latex_edit_enabled=True,
        prolog_edit_enabled=True,
        haskell_edit_enabled=True,
        lua_edit_enabled=True,
        julia_edit_enabled=True,
        shell_edit_enabled=True,
        matlab_edit_enabled=True,
        groovy_edit_enabled=True,
        swift_edit_enabled=True,
        log_edit_enabled=True,
    )

    for name in (
        "create_json_file",
        "inspect_json_file",
        "edit_json_file",
        "create_jsonl_file",
        "edit_jsonl_file",
        "create_r_file",
        "edit_r_file",
        "create_rust_file",
        "edit_rust_file",
        "create_go_file",
        "edit_go_file",
        "create_sql_file",
        "edit_sql_file",
        "create_php_file",
        "edit_php_file",
        "create_ruby_file",
        "edit_ruby_file",
        "create_latex_file",
        "edit_latex_file",
        "create_prolog_file",
        "edit_prolog_file",
        "create_haskell_file",
        "edit_haskell_file",
        "create_lua_file",
        "edit_lua_file",
        "create_julia_file",
        "edit_julia_file",
        "create_shell_file",
        "edit_shell_file",
        "create_matlab_file",
        "edit_matlab_file",
        "create_groovy_file",
        "edit_groovy_file",
        "create_swift_file",
        "edit_swift_file",
        "create_log_file",
        "edit_log_file",
    ):
        assert name not in read_only
        assert name in editable

    assert "expected_value" in editable  # JSON path edits
    assert "expected_text" in editable  # line edits
    assert "must parse as JSON" in editable  # JSONL line rule
    assert "never overwrite an existing file" in editable


def test_upload_context_advertises_powerpoint_editing_only_when_enabled():
    path = "chat_uploads/thread-a/report.pptx"

    read_only = build_upload_context_note([path])
    editable = build_upload_context_note([path], powerpoint_edit_enabled=True)

    assert "inspect_powerpoint" not in read_only
    assert "edit_powerpoint" not in read_only
    assert "inspect_powerpoint" in editable
    assert "edit_powerpoint" in editable
    assert "expected_text" in editable


def test_upload_context_advertises_excel_editing_only_when_enabled():
    path = "chat_uploads/thread-a/report.xlsx"

    read_only = build_upload_context_note([path])
    editable = build_upload_context_note([path], excel_edit_enabled=True)

    assert "edit_excel_spreadsheet" not in read_only
    assert "inspect_excel_spreadsheet" in editable
    assert "edit_excel_spreadsheet" in editable
    assert "expected_value" in editable


def test_upload_injects_context_into_next_turn(monkeypatch, isolated_settings, tmp_path):
    client, _ = _client(monkeypatch, isolated_settings, tmp_path)
    with client:
        thread_id = _start_thread(client)
        client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("notes.txt", b"hello from upload", "text/plain")},
        )

        # The next turn should carry a SystemMessage announcing the upload path
        # so the LLM knows the exact path to pass to the file tools.
        registry = client.app.state.session_registry
        session = registry.get(thread_id)
        graph = session.graph

        message = client.post(f"/chat/{thread_id}/message", json={"message": "summarize notes.txt"})
        assert message.status_code == 200

        system_texts = [
            getattr(m, "content", "")
            for m in graph.messages
            if m.__class__.__name__ == "SystemMessage"
        ]
        assert any(f"chat_uploads/{thread_id}/notes.txt" in text for text in system_texts)

        # The injected system note must not leak into the user-facing history.
        history = client.get(f"/chat/{thread_id}/history")
        roles = [turn["role"] for turn in history.json()["turns"]]
        assert "system" not in roles


def test_upload_context_not_repeated_on_later_turns(monkeypatch, isolated_settings, tmp_path):
    client, _ = _client(monkeypatch, isolated_settings, tmp_path)
    with client:
        thread_id = _start_thread(client)
        client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("notes.txt", b"hi", "text/plain")},
        )
        registry = client.app.state.session_registry
        graph = registry.get(thread_id).graph

        client.post(f"/chat/{thread_id}/message", json={"message": "first"})
        client.post(f"/chat/{thread_id}/message", json={"message": "second"})

        system_count = sum(1 for m in graph.messages if m.__class__.__name__ == "SystemMessage")
        # Announced once on the first turn after upload, not again on the second.
        assert system_count == 1


def test_upload_text_file_then_tool_reads_it(monkeypatch, isolated_settings, tmp_path):
    client, settings = _client(monkeypatch, isolated_settings, tmp_path)
    with client:
        thread_id = _start_thread(client)

        response = client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("notes.txt", b"hello from upload", "text/plain")},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["errors"] == []
        assert len(body["files"]) == 1
        saved = body["files"][0]
        assert saved["filename"] == "notes.txt"
        assert thread_id in saved["relative_path"]

        # The saved file must be readable by the file tool using the returned
        # relative path, proving the upload lands inside the file-read root.
        tool = build_text_file_tool(settings)
        result = tool.invoke({"path": saved["relative_path"]})
        assert "hello from upload" in result


def test_upload_docx_then_word_tool_extracts_text(monkeypatch, isolated_settings, tmp_path):
    client, settings = _client(monkeypatch, isolated_settings, tmp_path)
    with client:
        thread_id = _start_thread(client)

        response = client.post(
            f"/chat/{thread_id}/upload",
            files={
                "files": (
                    "report.docx",
                    _docx_bytes(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )

        assert response.status_code == 200
        saved = response.json()["files"][0]

        tool = build_word_tool(settings)
        result = tool.invoke({"path": saved["relative_path"]})
        assert "Quarterly revenue rose 12 percent." in result


def test_upload_rejects_disallowed_type(monkeypatch, isolated_settings, tmp_path):
    client, _ = _client(monkeypatch, isolated_settings, tmp_path)
    with client:
        thread_id = _start_thread(client)

        response = client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("evil.exe", b"MZ...", "application/octet-stream")},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["files"] == []
        assert len(body["errors"]) == 1
        assert "unsupported file type" in body["errors"][0].lower()


def test_upload_powerpoint_requires_editor_flag(monkeypatch, isolated_settings, tmp_path):
    client, _ = _client(monkeypatch, isolated_settings, tmp_path)
    with client:
        thread_id = _start_thread(client)
        response = client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("report.pptx", _pptx_bytes(), "application/octet-stream")},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["files"] == []
        assert len(body["errors"]) == 1
        assert "powerpoint uploads are disabled" in body["errors"][0].lower()


def test_upload_powerpoint_when_editor_is_enabled(monkeypatch, isolated_settings, tmp_path):
    client, _ = _client(
        monkeypatch,
        isolated_settings,
        tmp_path,
        powerpoint_edit_enabled=True,
    )
    with client:
        thread_id = _start_thread(client)
        response = client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("report.pptx", _pptx_bytes(), "application/octet-stream")},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["errors"] == []
        assert body["files"][0]["filename"] == "report.pptx"


def test_upload_unknown_thread_returns_404(monkeypatch, isolated_settings, tmp_path):
    client, _ = _client(monkeypatch, isolated_settings, tmp_path)
    with client:
        response = client.post(
            "/chat/missing-thread/upload",
            files={"files": ("notes.txt", b"data", "text/plain")},
        )

        assert response.status_code == 404


def test_delete_thread_removes_uploaded_files(monkeypatch, isolated_settings, tmp_path):
    client, _ = _client(monkeypatch, isolated_settings, tmp_path)
    with client:
        thread_id = _start_thread(client)
        client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("notes.txt", b"hello", "text/plain")},
        )
        upload_dir = tmp_path / "files" / "chat_uploads" / thread_id
        assert upload_dir.exists()

        deleted = client.delete(f"/chat/{thread_id}")
        assert deleted.status_code == 200
        assert not upload_dir.exists()


def test_upload_edit_artifact_download_and_cleanup(
    monkeypatch,
    isolated_settings,
    tmp_path,
):
    docx = pytest.importorskip("docx")
    buffer = io.BytesIO()
    document = docx.Document()
    document.add_paragraph("Original title")
    document.save(buffer)

    client, settings = _client(
        monkeypatch,
        isolated_settings,
        tmp_path,
        word_edit_enabled=True,
    )
    with client:
        thread_id = _start_thread(client)
        upload = client.post(
            f"/chat/{thread_id}/upload",
            files={
                "files": (
                    "report.docx",
                    buffer.getvalue(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert upload.status_code == 200
        saved = upload.json()["files"][0]

        session_root = chat_api.session_upload_dir(settings, thread_id)
        edit = edit_word_document(
            saved["relative_path"],
            operations=[
                WordEditOperation(
                    action="replace_paragraph",
                    paragraph_index=0,
                    expected_text="Original title",
                    new_text="Updated title",
                )
            ],
            session_root=session_root,
            file_root=Path(settings.file_read_root),
            max_bytes=settings.file_read_max_bytes,
            thread_id=thread_id,
        )
        assert edit.artifact is not None, edit.content
        artifact = normalize_file_artifact(edit.artifact)

        assert artifact is not None
        download = client.get(artifact["url"])
        assert download.status_code == 200
        assert download.headers["content-type"].startswith(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        downloaded = docx.Document(io.BytesIO(download.content))
        assert downloaded.paragraphs[0].text == "Updated title"

        second_thread = _start_thread(client)
        assert client.get(f"/chat/{second_thread}/files/{artifact['filename']}").status_code == 404
        assert client.get(f"/chat/{thread_id}/files/missing.docx").status_code == 404
        assert client.get(f"/chat/unknown/files/{artifact['filename']}").status_code == 404

        deleted = client.delete(f"/chat/{thread_id}")
        assert deleted.status_code == 200
        assert not session_root.exists()


def test_upload_edit_excel_artifact_download_and_cleanup(
    monkeypatch,
    isolated_settings,
    tmp_path,
):
    pytest.importorskip("openpyxl")
    from openpyxl import Workbook, load_workbook

    buffer = io.BytesIO()
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Data"
    sheet.append(["Item", "Qty"])
    sheet.append(["Widget", 10])
    workbook.save(buffer)

    client, settings = _client(
        monkeypatch,
        isolated_settings,
        tmp_path,
        excel_edit_enabled=True,
    )
    with client:
        thread_id = _start_thread(client)
        upload = client.post(
            f"/chat/{thread_id}/upload",
            files={
                "files": (
                    "report.xlsx",
                    buffer.getvalue(),
                    XLSX_MIME_TYPE,
                )
            },
        )
        assert upload.status_code == 200
        saved = upload.json()["files"][0]

        session_root = chat_api.session_upload_dir(settings, thread_id)
        edit = edit_excel(
            saved["relative_path"],
            operations=[
                ExcelEditOperation(
                    action="set_cell",
                    sheet="Data",
                    cell="A2",
                    expected_value="Widget",
                    value="Gizmo",
                )
            ],
            session_root=session_root,
            file_root=Path(settings.file_read_root),
            max_bytes=settings.file_read_max_bytes,
            thread_id=thread_id,
        )
        assert edit.artifact is not None, edit.content
        artifact = normalize_file_artifact(edit.artifact)

        assert artifact is not None
        assert artifact["mimeType"] == XLSX_MIME_TYPE
        download = client.get(artifact["url"])
        assert download.status_code == 200
        assert download.headers["content-type"].startswith(XLSX_MIME_TYPE)
        edited = load_workbook(io.BytesIO(download.content), data_only=False)
        assert edited["Data"]["A2"].value == "Gizmo"

        deleted = client.delete(f"/chat/{thread_id}")
        assert deleted.status_code == 200
        assert not session_root.exists()


def test_upload_edit_text_artifact_download_and_cleanup(
    monkeypatch,
    isolated_settings,
    tmp_path,
):
    client, settings = _client(
        monkeypatch,
        isolated_settings,
        tmp_path,
        text_edit_enabled=True,
    )
    with client:
        thread_id = _start_thread(client)
        upload = client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("notes.txt", b"alpha\r\nbeta\r\n", "text/plain")},
        )
        assert upload.status_code == 200
        saved = upload.json()["files"][0]

        session_root = chat_api.session_upload_dir(settings, thread_id)
        edit = edit_text_file(
            saved["relative_path"],
            operations=[
                TextEditOperation(
                    action="replace_line",
                    line_index=1,
                    expected_text="beta",
                    new_text="gamma",
                )
            ],
            session_root=session_root,
            file_root=Path(settings.file_read_root),
            max_bytes=settings.file_read_max_bytes,
            thread_id=thread_id,
        )
        assert edit.artifact is not None, edit.content
        artifact = normalize_file_artifact(edit.artifact)

        assert artifact is not None
        assert artifact["mimeType"] == "text/plain"
        download = client.get(artifact["url"])
        assert download.status_code == 200
        assert download.headers["content-type"].startswith("text/plain")
        assert download.content == b"alpha\r\ngamma\r\n"


def test_create_text_artifact_download_and_cleanup(
    monkeypatch,
    isolated_settings,
    tmp_path,
):
    client, settings = _client(
        monkeypatch,
        isolated_settings,
        tmp_path,
        text_edit_enabled=True,
    )
    with client:
        thread_id = _start_thread(client)
        session_root = chat_api.session_upload_dir(settings, thread_id)
        created = create_text_file(
            "todo",
            "first\nsecond\n",
            session_root=session_root,
            file_root=Path(settings.file_read_root),
            max_bytes=settings.file_read_max_bytes,
            thread_id=thread_id,
        )
        assert created.artifact is not None, created.content
        artifact = normalize_file_artifact(created.artifact)
        assert artifact is not None
        assert artifact["filename"] == "todo.txt"
        download = client.get(artifact["url"])
        assert download.status_code == 200
        assert download.content == b"first\nsecond\n"
        assert client.delete(f"/chat/{thread_id}").status_code == 200
        assert not session_root.exists()


def test_create_pdf_artifact_download_and_cleanup(
    monkeypatch,
    isolated_settings,
    tmp_path,
):
    client, settings = _client(
        monkeypatch,
        isolated_settings,
        tmp_path,
        pdf_edit_enabled=True,
    )
    with client:
        thread_id = _start_thread(client)
        session_root = chat_api.session_upload_dir(settings, thread_id)
        created = create_pdf_document(
            "report",
            blocks=[PdfContentBlock(kind="paragraph", text="PDF download test")],
            session_root=session_root,
            file_root=Path(settings.file_read_root),
            max_bytes=settings.file_read_max_bytes,
            thread_id=thread_id,
        )
        assert created.artifact is not None, created.content
        artifact = normalize_file_artifact(created.artifact)
        assert artifact is not None
        assert artifact["filename"] == "report.pdf"
        download = client.get(artifact["url"])
        assert download.status_code == 200
        assert download.headers["content-type"].startswith("application/pdf")
        assert download.content.startswith(b"%PDF-")
        assert client.delete(f"/chat/{thread_id}").status_code == 200
        assert not session_root.exists()


def test_upload_returns_all_session_files_after_sequential_uploads(
    monkeypatch, isolated_settings, tmp_path
):
    # Regression: the upload response used to list only the files in the
    # current request, so the client (which clears and re-renders the chip
    # strip from `data.files`) would drop chips from earlier uploads — the
    # newest chip appeared to replace/overlap the older one. The response
    # must mirror the DELETE endpoint and return the cumulative session list.
    client, _ = _client(monkeypatch, isolated_settings, tmp_path)
    with client:
        thread_id = _start_thread(client)

        first = client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("notes.txt", b"first file", "text/plain")},
        )
        assert first.status_code == 200
        assert [f["filename"] for f in first.json()["files"]] == ["notes.txt"]

        second = client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("todo.txt", b"second file", "text/plain")},
        )
        assert second.status_code == 200
        assert [f["filename"] for f in second.json()["files"]] == [
            "notes.txt",
            "todo.txt",
        ]


def test_delete_upload_removes_file_and_returns_remaining(monkeypatch, isolated_settings, tmp_path):
    client, settings = _client(monkeypatch, isolated_settings, tmp_path)
    with client:
        thread_id = _start_thread(client)
        client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("notes.txt", b"keep me", "text/plain")},
        )
        client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("todo.txt", b"delete me", "text/plain")},
        )

        response = client.delete(f"/chat/{thread_id}/files/todo.txt")
        assert response.status_code == 200
        body = response.json()
        assert body["errors"] == []
        assert [f["filename"] for f in body["files"]] == ["notes.txt"]

        # The deleted file is gone from disk; the kept file is intact.
        names = {Path(p).name for p in chat_api.list_session_uploads(settings, thread_id)}
        assert "todo.txt" not in names
        assert "notes.txt" in names
        kept = chat_api.session_upload_dir(settings, thread_id) / "notes.txt"
        assert kept.read_bytes() == b"keep me"


def test_delete_upload_404_for_missing_file(monkeypatch, isolated_settings, tmp_path):
    client, _ = _client(monkeypatch, isolated_settings, tmp_path)
    with client:
        thread_id = _start_thread(client)
        response = client.delete(f"/chat/{thread_id}/files/never.txt")
        assert response.status_code == 404


def test_delete_upload_404_for_unknown_thread(monkeypatch, isolated_settings, tmp_path):
    client, _ = _client(monkeypatch, isolated_settings, tmp_path)
    with client:
        response = client.delete("/chat/missing-thread/files/notes.txt")
        assert response.status_code == 404


def test_delete_upload_re_announces_remaining(monkeypatch, isolated_settings, tmp_path):
    client, settings = _client(monkeypatch, isolated_settings, tmp_path)
    with client:
        thread_id = _start_thread(client)
        client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("a.txt", b"aaa", "text/plain")},
        )
        client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("b.txt", b"bbb", "text/plain")},
        )
        # Capture the tool-ready relative paths the context note will list.
        paths = chat_api.list_session_uploads(settings, thread_id)
        a_path = next(p for p in paths if p.endswith("a.txt"))
        b_path = next(p for p in paths if p.endswith("b.txt"))

        registry = client.app.state.session_registry
        graph = registry.get(thread_id).graph

        client.post(f"/chat/{thread_id}/message", json={"message": "first"})
        client.delete(f"/chat/{thread_id}/files/a.txt")
        client.post(f"/chat/{thread_id}/message", json={"message": "second"})

        system_texts = [
            getattr(m, "content", "")
            for m in graph.messages
            if m.__class__.__name__ == "SystemMessage"
        ]
        # First turn announced both; deleting a.txt clears the announced set, so
        # the second turn re-emits a fresh note listing only the remaining file.
        assert len(system_texts) == 2
        assert b_path in system_texts[1]
        assert a_path not in system_texts[1]


def _indexing_client(
    monkeypatch,
    isolated_settings,
    tmp_path,
):
    """Client whose upload-indexing path is faked at the ChromaRetriever seam.

    The real store is not built in tests; instead the provider class used by
    the indexing service is replaced with a recorder, so the endpoint wiring
    (migration, flags, delete-by-source) is exercised without embeddings or
    network access.
    """
    import threading

    from src.backend.application import upload_indexing as upload_indexing_module

    settings = isolated_settings(
        source_urls=["https://chat-default.test"],
        web_search_enabled=False,
        file_read_enabled=True,
        file_read_root=str(tmp_path / "files"),
        file_read_max_bytes=1_000_000,
        upload_indexing_enabled=True,
    )
    monkeypatch.setattr(chat_api, "load_settings", lambda: settings)
    monkeypatch.setattr(
        chat_api,
        "build_chat_graph",
        lambda *args, **kwargs: _FakeGraph(),
    )

    lock = threading.Lock()
    indexed: list[dict] = []
    deleted: list[str] = []

    class FakeProvider:
        def __init__(self, provider_settings, **_kwargs) -> None:
            self.settings = provider_settings

        def index_documents(self, documents, *, parent_docstore_additions=None):
            with lock:
                indexed.append(
                    {
                        "count": len(documents),
                        "sources": sorted({d.metadata.get("source", "") for d in documents}),
                    }
                )
            return len(documents)

        def delete_documents_by_source(self, source):
            with lock:
                deleted.append(source)
            return 0

    monkeypatch.setattr(
        upload_indexing_module,
        "ChromaRetriever",
        FakeProvider,
    )
    return (
        TestClient(chat_api.create_app()),
        settings,
        {"indexed": indexed, "deleted": deleted},
    )


def test_upload_indexes_file_when_enabled(monkeypatch, isolated_settings, tmp_path):
    client, settings, calls = _indexing_client(monkeypatch, isolated_settings, tmp_path)
    with client:
        thread_id = _start_thread(client)
        response = client.post(
            f"/chat/{thread_id}/upload",
            files={
                "files": (
                    "notes.txt",
                    b"Substantial content about retrieval pipelines, embedding "
                    b"indexes, chunk storage, and grounded question answering.",
                    "text/plain",
                )
            },
        )
        assert response.status_code == 200
        assert response.json()["errors"] == []
        assert calls["indexed"], "upload should have been indexed"
        assert all(
            call["sources"] == [f"chat_uploads/{thread_id}/notes.txt"] for call in calls["indexed"]
        )
        # Migration to an isolated store must have happened before indexing.
        session = client.app.state.session_registry.get(thread_id)
        assert session.isolated_chroma is True


def test_upload_indexing_failure_reports_error_but_saves_file(
    monkeypatch, isolated_settings, tmp_path
):
    client, settings, calls = _indexing_client(monkeypatch, isolated_settings, tmp_path)

    class FailingProvider:
        def __init__(self, provider_settings, **_kwargs) -> None:
            raise RuntimeError("no vector store")

    monkeypatch.setattr(
        "src.backend.application.upload_indexing.ChromaRetriever",
        FailingProvider,
    )
    with client:
        thread_id = _start_thread(client)
        response = client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("notes.txt", b"some readable content", "text/plain")},
        )
        assert response.status_code == 200
        body = response.json()
        # The file saved and is listed; the indexing failure is reported.
        assert [f["filename"] for f in body["files"]] == ["notes.txt"]
        assert body["errors"]
        assert "could not index it for search" in body["errors"][0]


def test_delete_upload_removes_indexed_chunks(monkeypatch, isolated_settings, tmp_path):
    client, settings, calls = _indexing_client(monkeypatch, isolated_settings, tmp_path)
    with client:
        thread_id = _start_thread(client)
        client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("notes.txt", b"some readable content", "text/plain")},
        )
        calls["deleted"].clear()

        response = client.delete(f"/chat/{thread_id}/files/notes.txt")
        assert response.status_code == 200
        assert calls["deleted"] == [f"chat_uploads/{thread_id}/notes.txt"]


def test_upload_indexing_disabled_keeps_legacy_behavior(monkeypatch, isolated_settings, tmp_path):
    client, settings, calls = _indexing_client(monkeypatch, isolated_settings, tmp_path)
    with client:
        thread_id = _start_thread(client)
        session = client.app.state.session_registry.get(thread_id)
        from dataclasses import replace as _replace

        session.settings = _replace(session.settings, upload_indexing_enabled=False)
        response = client.post(
            f"/chat/{thread_id}/upload",
            files={"files": ("notes.txt", b"content", "text/plain")},
        )
        assert response.status_code == 200
        assert response.json()["errors"] == []
        assert calls["indexed"] == []
        assert session.isolated_chroma is False
