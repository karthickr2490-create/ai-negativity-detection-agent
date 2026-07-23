
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from threading import RLock
from uuid import uuid4

from app.agent import (
    AgentOutputError,
    AgentUnavailableError,
    NegativityDetectionAgent,
)
from app.schemas import NegativityAnalysis, NegativityRequest


logger = logging.getLogger("negativity_agent.jobs")


class JobNotFoundError(KeyError):
    """Raised when an analysis job does not exist."""


class JobQueueFullError(RuntimeError):
    """Raised when the in-memory development queue is full."""


@dataclass(slots=True)
class AnalysisJobRecord:
    """Internal state stored for one analysis job."""

    job_id: str
    request_id: str | None
    conversation_id: str | None
    status: str
    submitted_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    result: NegativityAnalysis | None = None
    error: str | None = None


class AnalysisJobManager:
    """
    In-memory background analysis-job manager.

    The long-running synchronous agent.analyse() operation is executed in a
    worker thread. API requests can therefore return a job ID immediately.

    This implementation is suitable for development, testing and Codespaces.
    Job records are process-local and are lost when Uvicorn restarts.

    A production deployment should replace this with a durable queue and
    result store such as SQS plus DynamoDB, Redis, Celery or another approved
    distributed job system.
    """

    def __init__(
        self,
        *,
        agent: NegativityDetectionAgent,
        max_workers: int = 1,
        maximum_tracked_jobs: int = 100,
        retention_seconds: int = 3600,
    ) -> None:
        self._agent = agent
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="negativity-job",
        )
        self._maximum_tracked_jobs = maximum_tracked_jobs
        self._retention = timedelta(seconds=retention_seconds)

        self._records: dict[str, AnalysisJobRecord] = {}
        self._lock = RLock()
        self._closed = False

    @staticmethod
    def _now() -> datetime:
        """Return the current timezone-aware UTC time."""
        return datetime.now(timezone.utc)

    def submit(
        self,
        request: NegativityRequest,
    ) -> AnalysisJobRecord:
        """
        Register and queue a new analysis job.

        Returns immediately without waiting for the AI analysis.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "The analysis job manager is shutting down."
                )

            self._remove_expired_locked()

            if len(self._records) >= self._maximum_tracked_jobs:
                raise JobQueueFullError(
                    "The analysis queue is full. Try again after an "
                    "existing job completes or expires."
                )

            job_id = f"JOB-{uuid4().hex[:12].upper()}"

            record = AnalysisJobRecord(
                job_id=job_id,
                request_id=request.request_id,
                conversation_id=request.conversation_id,
                status="queued",
                submitted_at=self._now(),
            )

            self._records[job_id] = record

        # Keep the queued request independent of the FastAPI request object.
        request_copy = request.model_copy(deep=True)

        self._executor.submit(
            self._run_job,
            job_id,
            request_copy,
        )

        return replace(record)

    def get(
        self,
        job_id: str,
    ) -> AnalysisJobRecord:
        """Return a safe snapshot of the requested job record."""
        with self._lock:
            self._remove_expired_locked()

            record = self._records.get(job_id)

            if record is None:
                raise JobNotFoundError(job_id)

            return replace(record)

    def _run_job(
        self,
        job_id: str,
        request: NegativityRequest,
    ) -> None:
        """Run one queued analysis inside a worker thread."""
        with self._lock:
            record = self._records.get(job_id)

            if record is None:
                return

            record.status = "running"
            record.started_at = self._now()

        logger.info(
            "Analysis job started job_id=%s request_id=%s",
            job_id,
            request.request_id,
        )

        try:
            result = self._agent.analyse(request)

        except (
            AgentUnavailableError,
            AgentOutputError,
            ValueError,
        ) as error:
            self._mark_failed(
                job_id=job_id,
                detail=str(error),
            )
            return

        except Exception:
            logger.exception(
                "Unexpected analysis-job failure job_id=%s",
                job_id,
            )

            self._mark_failed(
                job_id=job_id,
                detail=(
                    "Unexpected internal error while processing "
                    "the analysis job."
                ),
            )
            return

        with self._lock:
            record = self._records.get(job_id)

            if record is None:
                return

            record.status = "completed"
            record.completed_at = self._now()
            record.result = result
            record.request_id = result.request_id
            record.conversation_id = result.conversation_id
            record.error = None

        logger.info(
            "Analysis job completed job_id=%s request_id=%s "
            "conversation_id=%s score=%s duration_ms=%s",
            job_id,
            result.request_id,
            result.conversation_id,
            result.negative_temperature,
            result.processing_time_ms,
        )

    def _mark_failed(
        self,
        *,
        job_id: str,
        detail: str,
    ) -> None:
        """Mark a background job as failed."""
        with self._lock:
            record = self._records.get(job_id)

            if record is None:
                return

            record.status = "failed"
            record.completed_at = self._now()
            record.error = detail
            record.result = None

        logger.warning(
            "Analysis job failed job_id=%s detail=%s",
            job_id,
            detail,
        )

    def _remove_expired_locked(self) -> None:
        """
        Remove completed or failed jobs after the retention period.

        The caller must already hold self._lock.
        """
        cutoff = self._now() - self._retention

        expired_job_ids = [
            job_id
            for job_id, record in self._records.items()
            if record.status in {"completed", "failed"}
            and record.completed_at is not None
            and record.completed_at < cutoff
        ]

        for job_id in expired_job_ids:
            self._records.pop(job_id, None)

    def shutdown(self) -> None:
        """Stop accepting work and shut down the worker executor."""
        with self._lock:
            self._closed = True

        self._executor.shutdown(
            wait=False,
            cancel_futures=False,
        )