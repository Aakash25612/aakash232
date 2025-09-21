import base64
from io import BytesIO
from typing import Any
from unittest.mock import MagicMock
from unittest.mock import patch

import pytest

from onyx.file_store.models import ChatFileType
from onyx.file_store.models import InMemoryChatFile
from onyx.tools.tool_implementations.analysis.analysis_tool import (
    ANALYSIS_TOOL_RESPONSE_ID,
)
from onyx.tools.tool_implementations.analysis.analysis_tool import AnalysisArtifact
from onyx.tools.tool_implementations.analysis.analysis_tool import AnalysisTool
from onyx.tools.tool_implementations.analysis.analysis_tool import AnalysisToolResult


class FakeFileStore:
    def __init__(self) -> None:
        self.saved: dict[str, dict[str, Any]] = {}
        self.records: dict[str, Any] = {}
        self._counter = 0

    def save_file(
        self,
        content: BytesIO,
        display_name: str | None,
        file_origin: Any,
        file_type: str,
        file_metadata: dict[str, Any] | None = None,
        file_id: str | None = None,
    ) -> str:
        data = content.read()
        self._counter += 1
        final_id = file_id or f"artifact-{self._counter}"
        self.saved[final_id] = {
            "content": data,
            "display_name": display_name,
            "origin": file_origin,
            "file_type": file_type,
            "metadata": file_metadata,
        }
        # Minimal record object with expected attributes
        self.records[final_id] = type(
            "Record",
            (),
            {
                "display_name": display_name,
                "file_type": file_type,
            },
        )()
        return final_id

    def read_file(self, file_id: str, mode: str | None = None) -> BytesIO:
        data = self.saved[file_id]["content"]
        return BytesIO(data)

    def read_file_record(self, file_id: str) -> Any:
        return self.records[file_id]

    def initialize(self) -> None:  # pragma: no cover - No-op for fake store
        return None


def _build_mock_response(payload: dict[str, Any]) -> MagicMock:
    response = MagicMock()
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


def test_analysis_tool_persists_artifacts_and_returns_result() -> None:
    fake_store = FakeFileStore()
    input_file = InMemoryChatFile(
        file_id="input-1",
        content=b"print('hello')",
        file_type=ChatFileType.PLAIN_TEXT,
        filename="script.py",
    )

    artifact_bytes = b"artifact contents"
    ci_response = {
        "stdout": "completed",
        "stderr": "",
        "exit_code": 0,
        "execution_time_ms": 42,
        "files": [
            {
                "path": "outputs/report.txt",
                "kind": "file",
                "content_base64": base64.b64encode(artifact_bytes).decode("utf-8"),
                "mime_type": "text/plain",
            }
        ],
        "metadata": {"session": "abc123"},
    }

    with patch(
        "onyx.tools.tool_implementations.analysis.analysis_tool.get_default_file_store",
        return_value=fake_store,
    ), patch(
        "onyx.tools.tool_implementations.analysis.analysis_tool.requests.post",
        return_value=_build_mock_response(ci_response),
    ) as mock_post:
        tool = AnalysisTool(
            tool_id=1,
            base_url="http://code-interpreter",
            default_timeout_ms=60_000,
            request_timeout_seconds=30,
            available_files=[input_file],
        )

        responses = list(
            tool.run(
                code="print('hello')", files=[{"id": "input-1", "path": "script.py"}]
            )
        )

    assert len(responses) == 1
    response = responses[0]
    assert response.id == ANALYSIS_TOOL_RESPONSE_ID
    assert isinstance(response.response, AnalysisToolResult)

    result = response.response
    assert result.stdout == "completed"
    assert result.stderr is None
    assert result.exit_code == 0
    assert result.execution_time_ms == 42
    assert result.metadata == {"session": "abc123"}

    assert len(result.artifacts) == 1
    artifact = result.artifacts[0]
    assert isinstance(artifact, AnalysisArtifact)
    assert artifact.file_id is not None
    assert artifact.file_id in fake_store.saved
    assert fake_store.saved[artifact.file_id]["content"] == artifact_bytes
    assert artifact.display_name == "report.txt"
    assert artifact.mime_type == "text/plain"

    payload = mock_post.call_args.kwargs["json"]
    assert payload["code"] == "print('hello')"
    assert payload["timeout_ms"] == 60_000
    assert len(payload["files"]) == 1
    staged_file = payload["files"][0]
    assert staged_file["path"] == "script.py"
    assert base64.b64decode(staged_file["content_base64"]) == input_file.content


def test_analysis_tool_loads_inputs_from_filestore_when_not_preloaded() -> None:
    fake_store = FakeFileStore()
    stored_content = b"value1,value2\n1,2\n"
    fake_store.saved["input-2"] = {
        "content": stored_content,
        "display_name": "data.csv",
        "origin": None,
        "file_type": "text/csv",
        "metadata": None,
    }
    fake_store.records["input-2"] = type(
        "Record",
        (),
        {"display_name": "data.csv", "file_type": "text/csv"},
    )()

    ci_response = {
        "stdout": "done",
        "stderr": None,
        "exit_code": 0,
        "duration_ms": 10,
        "files": [],
    }

    with patch(
        "onyx.tools.tool_implementations.analysis.analysis_tool.get_default_file_store",
        return_value=fake_store,
    ), patch(
        "onyx.tools.tool_implementations.analysis.analysis_tool.requests.post",
        return_value=_build_mock_response(ci_response),
    ) as mock_post:
        tool = AnalysisTool(
            tool_id=2,
            base_url="http://code-interpreter",
            default_timeout_ms=90_000,
            request_timeout_seconds=15,
        )

        responses = list(tool.run(code="print('loaded')", files=[{"id": "input-2"}]))

    assert len(responses) == 1
    payload = mock_post.call_args.kwargs["json"]
    staged_file = payload["files"][0]
    assert staged_file["path"] == "data.csv"
    assert base64.b64decode(staged_file["content_base64"]) == stored_content

    # Ensure the tool cached the file for future runs
    assert "input-2" in tool._available_files  # type: ignore[attr-defined]
    cached_file = tool._available_files["input-2"]  # type: ignore[index]
    assert isinstance(cached_file, InMemoryChatFile)
    assert cached_file.filename == "data.csv"
    assert cached_file.file_type == ChatFileType.CSV


def test_analysis_tool_raises_on_service_error() -> None:
    fake_store = FakeFileStore()
    input_file = InMemoryChatFile(
        file_id="input-3",
        content=b"print('boom')",
        file_type=ChatFileType.PLAIN_TEXT,
        filename="boom.py",
    )

    error_response = {"error": {"message": "Execution failed"}}

    with patch(
        "onyx.tools.tool_implementations.analysis.analysis_tool.get_default_file_store",
        return_value=fake_store,
    ), patch(
        "onyx.tools.tool_implementations.analysis.analysis_tool.requests.post",
        return_value=_build_mock_response(error_response),
    ):
        tool = AnalysisTool(
            tool_id=3,
            base_url="http://code-interpreter",
            default_timeout_ms=30_000,
            request_timeout_seconds=10,
            available_files=[input_file],
        )

        with pytest.raises(
            ValueError, match="Code Interpreter reported an error: Execution failed"
        ):
            list(tool.run(code="print('boom')", files=[{"id": "input-3"}]))
