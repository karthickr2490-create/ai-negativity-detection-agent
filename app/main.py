import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.agent import (
    AgentUnavailableError,
    NegativityDetectionAgent,
)
from app.config import get_settings
from app.jobs import (
    AnalysisJobManager,
    AnalysisJobRecord,
    JobNotFoundError,
    JobQueueFullError,
)
from app.schemas import (
    ErrorResponse,
    HealthResponse,
    JobResultResponse,
    JobStatusResponse,
    JobSubmissionResponse,
    NegativityAnalysis,
    NegativityRequest,
    ReadinessResponse,
)
from app.security import verify_api_key


settings = get_settings()

logger = logging.getLogger("negativity_agent")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)


agent = NegativityDetectionAgent(settings)

# One worker is appropriate for the current two-core Codespace.
# Multiple simultaneous Ollama generations could exhaust memory and make
# every request slower.
job_manager = AnalysisJobManager(
    agent=agent,
    max_workers=1,
    maximum_tracked_jobs=100,
    retention_seconds=3600,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """
    Handle application startup and shutdown.

    The model can optionally be warmed during startup. On shutdown, the
    in-memory background-job manager stops accepting new work.
    """
    if settings.warm_model_on_startup:
        try:
            agent.warm_up()

            logger.info(
                "Model warm-up completed for %s",
                settings.model_name,
            )

        except AgentUnavailableError as error:
            # Keep the API alive so /ready can report the problem.
            logger.warning(
                "Model warm-up failed: %s",
                error,
            )

    try:
        yield

    finally:
        job_manager.shutdown()

        logger.info(
            "Analysis job manager shut down."
        )


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Semantic, context-aware conversation negativity detection. "
        "Long-running AI analyses are processed asynchronously. "
        "POST /v1/analyze returns a job ID immediately, and clients "
        "poll the job-status and result endpoints."
    ),
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.parsed_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


def _job_urls(job_id: str) -> tuple[str, str]:
    """Return relative status and result URLs for a job."""
    return (
        f"/v1/jobs/{job_id}",
        f"/v1/jobs/{job_id}/result",
    )


def _build_job_status_response(
    record: AnalysisJobRecord,
) -> JobStatusResponse:
    """Convert an internal job record into the public status contract."""
    status_url, result_url = _job_urls(record.job_id)

    return JobStatusResponse(
        job_id=record.job_id,
        status=record.status,
        request_id=record.request_id,
        conversation_id=record.conversation_id,
        submitted_at=record.submitted_at,
        started_at=record.started_at,
        completed_at=record.completed_at,
        result_available=(
            record.status == "completed"
            and record.result is not None
        ),
        status_url=status_url,
        result_url=result_url,
        error=record.error,
    )


def _get_job_or_404(
    job_id: str,
) -> AnalysisJobRecord:
    """Retrieve a job or raise a public HTTP 404 response."""
    try:
        return job_manager.get(job_id)

    except JobNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Analysis job '{job_id}' was not found or has expired."
            ),
        ) from error


@app.get(
    "/",
    tags=["Service"],
    summary="Service information",
)
def service_information() -> dict[str, str]:
    """Return the main public API paths."""
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/health",
        "readiness": "/ready",
        "submit_analysis": "/v1/analyze",
        "job_status": "/v1/jobs/{job_id}",
        "job_result": "/v1/jobs/{job_id}/result",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Service"],
    summary="Liveness check",
)
def health() -> HealthResponse:
    """Confirm that the FastAPI process is alive."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
    )


@app.get(
    "/ready",
    response_model=ReadinessResponse,
    tags=["Service"],
    summary="Model readiness check",
)
def ready() -> ReadinessResponse:
    """Check whether Ollama and the configured model are available."""
    is_ready, detail = agent.check_ready()

    return ReadinessResponse(
        ready=is_ready,
        model_name=settings.model_name,
        ollama_host=settings.ollama_host,
        detail=detail,
    )


@app.get(
    "/v1/schemas/input",
    tags=["Schemas"],
    summary="Get the analysis-input JSON Schema",
)
def input_schema() -> dict:
    """Return the public analysis-request schema."""
    return NegativityRequest.model_json_schema()


@app.get(
    "/v1/schemas/output",
    tags=["Schemas"],
    summary="Get the completed-analysis JSON Schema",
)
def output_schema() -> dict:
    """Return the completed negativity-analysis schema."""
    return NegativityAnalysis.model_json_schema()


@app.get(
    "/v1/schemas/job-submission",
    tags=["Schemas"],
    summary="Get the job-submission JSON Schema",
)
def job_submission_schema() -> dict:
    """Return the asynchronous submission-response schema."""
    return JobSubmissionResponse.model_json_schema()


@app.get(
    "/v1/schemas/job-status",
    tags=["Schemas"],
    summary="Get the job-status JSON Schema",
)
def job_status_schema() -> dict:
    """Return the asynchronous job-status schema."""
    return JobStatusResponse.model_json_schema()


@app.get(
    "/v1/schemas/job-result",
    tags=["Schemas"],
    summary="Get the job-result JSON Schema",
)
def job_result_schema() -> dict:
    """Return the completed job-result schema."""
    return JobResultResponse.model_json_schema()


@app.post(
    "/v1/analyze",
    response_model=JobSubmissionResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["Detection"],
    summary="Submit conversation-negativity analysis",
    description=(
        "Accepts the conversation and returns a job ID immediately. "
        "Poll the returned status_url until the job reaches completed "
        "or failed."
    ),
    dependencies=[Depends(verify_api_key)],
)
def submit_analysis(
    request: NegativityRequest,
) -> JobSubmissionResponse:
    """
    Queue a long-running AI analysis and return immediately.

    The two-pass AI operation runs in the background job worker.
    """
    if len(request.messages) > settings.maximum_allowed_messages:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Too many messages. Maximum allowed: "
                f"{settings.maximum_allowed_messages}."
            ),
        )

    try:
        record = job_manager.submit(request)

    except JobQueueFullError as error:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(error),
        ) from error

    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error

    status_url, result_url = _job_urls(record.job_id)

    logger.info(
        "Analysis job accepted job_id=%s request_id=%s "
        "conversation_id=%s",
        record.job_id,
        request.request_id,
        request.conversation_id,
    )

    return JobSubmissionResponse(
        job_id=record.job_id,
        # Always report the accepted state as queued, even when the worker
        # begins immediately before this response is serialized.
        status="queued",
        submitted_at=record.submitted_at,
        status_url=status_url,
        result_url=result_url,
        detail=(
            "Analysis job accepted. Poll status_url until the job "
            "is completed or failed."
        ),
    )


@app.get(
    "/v1/jobs/{job_id}",
    response_model=JobStatusResponse,
    responses={
        401: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
    },
    tags=["Jobs"],
    summary="Get analysis-job status",
    dependencies=[Depends(verify_api_key)],
)
def get_job_status(
    job_id: str,
) -> JobStatusResponse:
    """
    Return the current job state.

    Possible states are queued, running, completed and failed.
    """
    record = _get_job_or_404(job_id)

    return _build_job_status_response(record)


@app.get(
    "/v1/jobs/{job_id}/result",
    response_model=JobResultResponse,
    responses={
        202: {
            "model": JobStatusResponse,
            "description": (
                "The analysis job is still queued or running."
            ),
        },
        401: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {
            "model": ErrorResponse,
            "description": "The analysis job failed.",
        },
        500: {"model": ErrorResponse},
    },
    tags=["Jobs"],
    summary="Get completed analysis result",
    dependencies=[Depends(verify_api_key)],
)
def get_job_result(
    job_id: str,
) -> JobResultResponse | JSONResponse:
    """
    Return the completed analysis.

    While the job is queued or running, this endpoint returns HTTP 202
    together with the current status object.
    """
    record = _get_job_or_404(job_id)

    if record.status in {"queued", "running"}:
        status_response = _build_job_status_response(record)

        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=status_response.model_dump(mode="json"),
        )

    if record.status == "failed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                record.error
                or "The analysis job failed without an error detail."
            ),
        )

    if (
        record.status != "completed"
        or record.result is None
        or record.completed_at is None
    ):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "The analysis job reached an invalid internal state."
            ),
        )

    return JobResultResponse(
        job_id=record.job_id,
        status="completed",
        completed_at=record.completed_at,
        result=record.result,
    )