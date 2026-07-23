from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app import main as main_module
from app.jobs import AnalysisJobRecord, JobNotFoundError
from app.schemas import NegativityAnalysis


client = TestClient(main_module.app)


def analysis_request() -> dict:
    """Return a valid request used by asynchronous API tests."""
    return {
        "request_id": "REQ-ASYNC-001",
        "conversation_id": "CONV-ASYNC-001",
        "messages": [
            {
                "speaker": "Customer",
                "message": "Could you confirm my delivery date?",
            },
            {
                "speaker": "Advisor",
                "message": "Your order will arrive tomorrow.",
            },
        ],
        "warning_threshold": 40,
        "max_context_messages": 8,
    }


def completed_analysis() -> NegativityAnalysis:
    """Return a valid completed result without calling Ollama."""
    return NegativityAnalysis(
        request_id="REQ-ASYNC-001",
        conversation_id="CONV-ASYNC-001",
        negative_temperature=3,
        level="calm",
        is_negative=False,
        emotional_state=[],
        evidence=[],
        explanation=(
            "The conversation is neutral and the request was resolved."
        ),
        confidence=0.98,
        requires_warning=False,
        warning_threshold=40,
        analysed_message_count=2,
        model_name="test-model",
        processing_time_ms=125000,
    )


def test_health() -> None:
    response = client.get("/health")

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == "ok"


def test_input_schema_is_available() -> None:
    response = client.get("/v1/schemas/input")

    assert response.status_code == 200
    assert "properties" in response.json()


def test_job_schemas_are_available() -> None:
    paths = [
        "/v1/schemas/job-submission",
        "/v1/schemas/job-status",
        "/v1/schemas/job-result",
    ]

    for path in paths:
        response = client.get(path)

        assert response.status_code == 200
        assert "properties" in response.json()


def test_invalid_empty_messages_are_rejected() -> None:
    response = client.post(
        "/v1/analyze",
        json={"messages": []},
    )

    assert response.status_code == 422


def test_submit_analysis_returns_job_immediately(
    monkeypatch,
) -> None:
    submitted_at = datetime.now(timezone.utc)

    def fake_submit(request):
        return AnalysisJobRecord(
            job_id="JOB-TEST123456",
            request_id=request.request_id,
            conversation_id=request.conversation_id,
            status="queued",
            submitted_at=submitted_at,
        )

    monkeypatch.setattr(
        main_module.job_manager,
        "submit",
        fake_submit,
    )

    response = client.post(
        "/v1/analyze",
        json=analysis_request(),
    )

    assert response.status_code == 202

    body = response.json()

    assert body["job_id"] == "JOB-TEST123456"
    assert body["status"] == "queued"
    assert body["status_url"] == (
        "/v1/jobs/JOB-TEST123456"
    )
    assert body["result_url"] == (
        "/v1/jobs/JOB-TEST123456/result"
    )


def test_get_running_job_status(
    monkeypatch,
) -> None:
    submitted_at = datetime.now(timezone.utc)

    record = AnalysisJobRecord(
        job_id="JOB-RUNNING123",
        request_id="REQ-ASYNC-001",
        conversation_id="CONV-ASYNC-001",
        status="running",
        submitted_at=submitted_at,
        started_at=submitted_at,
    )

    def fake_get(job_id: str):
        assert job_id == "JOB-RUNNING123"
        return record

    monkeypatch.setattr(
        main_module.job_manager,
        "get",
        fake_get,
    )

    response = client.get(
        "/v1/jobs/JOB-RUNNING123"
    )

    assert response.status_code == 200

    body = response.json()

    assert body["job_id"] == "JOB-RUNNING123"
    assert body["status"] == "running"
    assert body["result_available"] is False
    assert body["completed_at"] is None
    assert body["error"] is None


def test_result_endpoint_returns_202_while_running(
    monkeypatch,
) -> None:
    submitted_at = datetime.now(timezone.utc)

    record = AnalysisJobRecord(
        job_id="JOB-PENDING123",
        request_id="REQ-ASYNC-001",
        conversation_id="CONV-ASYNC-001",
        status="running",
        submitted_at=submitted_at,
        started_at=submitted_at,
    )

    monkeypatch.setattr(
        main_module.job_manager,
        "get",
        lambda job_id: record,
    )

    response = client.get(
        "/v1/jobs/JOB-PENDING123/result"
    )

    assert response.status_code == 202

    body = response.json()

    assert body["status"] == "running"
    assert body["result_available"] is False


def test_completed_job_returns_analysis_result(
    monkeypatch,
) -> None:
    submitted_at = datetime.now(timezone.utc)
    result = completed_analysis()

    record = AnalysisJobRecord(
        job_id="JOB-COMPLETE123",
        request_id=result.request_id,
        conversation_id=result.conversation_id,
        status="completed",
        submitted_at=submitted_at,
        started_at=submitted_at,
        completed_at=submitted_at,
        result=result,
    )

    monkeypatch.setattr(
        main_module.job_manager,
        "get",
        lambda job_id: record,
    )

    response = client.get(
        "/v1/jobs/JOB-COMPLETE123/result"
    )

    assert response.status_code == 200

    body = response.json()

    assert body["job_id"] == "JOB-COMPLETE123"
    assert body["status"] == "completed"
    assert body["result"]["negative_temperature"] == 3
    assert body["result"]["level"] == "calm"
    assert body["result"]["is_negative"] is False


def test_failed_job_result_returns_409(
    monkeypatch,
) -> None:
    submitted_at = datetime.now(timezone.utc)

    record = AnalysisJobRecord(
        job_id="JOB-FAILED123",
        request_id="REQ-ASYNC-001",
        conversation_id="CONV-ASYNC-001",
        status="failed",
        submitted_at=submitted_at,
        started_at=submitted_at,
        completed_at=submitted_at,
        error="The model returned an invalid response.",
    )

    monkeypatch.setattr(
        main_module.job_manager,
        "get",
        lambda job_id: record,
    )

    response = client.get(
        "/v1/jobs/JOB-FAILED123/result"
    )

    assert response.status_code == 409
    assert (
        response.json()["detail"]
        == "The model returned an invalid response."
    )


def test_unknown_job_returns_404(
    monkeypatch,
) -> None:
    def fake_get(job_id: str):
        raise JobNotFoundError(job_id)

    monkeypatch.setattr(
        main_module.job_manager,
        "get",
        fake_get,
    )

    response = client.get(
        "/v1/jobs/JOB-DOES-NOT-EXIST"
    )

    assert response.status_code == 404
    assert "not found or has expired" in response.json()["detail"]