import time

from app.agent import AgentOutputError
from app.jobs import AnalysisJobManager
from app.schemas import NegativityAnalysis, NegativityRequest


def build_request() -> NegativityRequest:
    return NegativityRequest(
        request_id="REQ-JOB-001",
        conversation_id="CONV-JOB-001",
        messages=[
            {
                "speaker": "Customer",
                "message": "Thank you for confirming.",
            }
        ],
        warning_threshold=40,
        max_context_messages=8,
    )


def build_result() -> NegativityAnalysis:
    return NegativityAnalysis(
        request_id="REQ-JOB-001",
        conversation_id="CONV-JOB-001",
        negative_temperature=1,
        level="calm",
        is_negative=False,
        emotional_state=[],
        evidence=[],
        explanation=(
            "The conversation is positive and contains no negativity."
        ),
        confidence=0.99,
        requires_warning=False,
        warning_threshold=40,
        analysed_message_count=1,
        model_name="test-model",
        processing_time_ms=100,
    )


class SuccessfulAgent:
    """Fast test double that avoids calling Ollama."""

    def analyse(
        self,
        request: NegativityRequest,
    ) -> NegativityAnalysis:
        return build_result()


class FailingAgent:
    """Test double that simulates invalid AI output."""

    def analyse(
        self,
        request: NegativityRequest,
    ) -> NegativityAnalysis:
        raise AgentOutputError(
            "The model response was invalid."
        )


def wait_for_terminal_status(
    manager: AnalysisJobManager,
    job_id: str,
    timeout_seconds: float = 2.0,
):
    """Poll until the background test job completes or fails."""
    deadline = time.monotonic() + timeout_seconds

    while time.monotonic() < deadline:
        record = manager.get(job_id)

        if record.status in {"completed", "failed"}:
            return record

        time.sleep(0.01)

    raise AssertionError(
        f"Job {job_id} did not finish within "
        f"{timeout_seconds} seconds."
    )


def test_successful_job_completes() -> None:
    manager = AnalysisJobManager(
        agent=SuccessfulAgent(),
        max_workers=1,
        maximum_tracked_jobs=10,
        retention_seconds=3600,
    )

    try:
        submitted = manager.submit(build_request())

        assert submitted.job_id.startswith("JOB-")

        completed = wait_for_terminal_status(
            manager,
            submitted.job_id,
        )

        assert completed.status == "completed"
        assert completed.result is not None
        assert completed.result.negative_temperature == 1
        assert completed.result.is_negative is False
        assert completed.error is None

    finally:
        manager.shutdown()


def test_failed_job_records_error() -> None:
    manager = AnalysisJobManager(
        agent=FailingAgent(),
        max_workers=1,
        maximum_tracked_jobs=10,
        retention_seconds=3600,
    )

    try:
        submitted = manager.submit(build_request())

        failed = wait_for_terminal_status(
            manager,
            submitted.job_id,
        )

        assert failed.status == "failed"
        assert failed.result is None
        assert failed.error == (
            "The model response was invalid."
        )

    finally:
        manager.shutdown()


def test_get_returns_independent_record_snapshot() -> None:
    manager = AnalysisJobManager(
        agent=SuccessfulAgent(),
        max_workers=1,
        maximum_tracked_jobs=10,
        retention_seconds=3600,
    )

    try:
        submitted = manager.submit(build_request())

        completed = wait_for_terminal_status(
            manager,
            submitted.job_id,
        )

        completed.status = "failed"

        stored_record = manager.get(
            submitted.job_id
        )

        assert stored_record.status == "completed"

    finally:
        manager.shutdown()