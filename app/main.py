import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from app.agent import (
    AgentOutputError,
    AgentUnavailableError,
    NegativityDetectionAgent,
)
from app.config import get_settings
from app.schemas import (
    ErrorResponse,
    HealthResponse,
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


@asynccontextmanager
async def lifespan(_: FastAPI):
    if settings.warm_model_on_startup:
        try:
            agent.warm_up()
            logger.info(
                "Model warm-up completed for %s",
                settings.model_name,
            )
        except AgentUnavailableError as error:
            # Keep the API alive so /ready can report the problem.
            logger.warning("Model warm-up failed: %s", error)
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Semantic, context-aware conversation negativity detection. "
        "The model performs the linguistic assessment without an "
        "application-level negative-keyword list."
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


@app.get(
    "/",
    tags=["Service"],
    summary="Service information",
)
def service_information() -> dict[str, str]:
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/health",
        "readiness": "/ready",
        "analyze": "/v1/analyze",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Service"],
    summary="Liveness check",
)
def health() -> HealthResponse:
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
    summary="Get the input JSON Schema",
)
def input_schema() -> dict:
    return NegativityRequest.model_json_schema()


@app.get(
    "/v1/schemas/output",
    tags=["Schemas"],
    summary="Get the output JSON Schema",
)
def output_schema() -> dict:
    return NegativityAnalysis.model_json_schema()


@app.post(
    "/v1/analyze",
    response_model=NegativityAnalysis,
    responses={
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["Detection"],
    summary="Analyse conversation negativity",
    dependencies=[Depends(verify_api_key)],
)
def analyze(request: NegativityRequest) -> NegativityAnalysis:
    try:
        result = agent.analyse(request)
        logger.info(
            "Analysis completed request_id=%s conversation_id=%s "
            "score=%s duration_ms=%s",
            result.request_id,
            result.conversation_id,
            result.negative_temperature,
            result.processing_time_ms,
        )
        return result
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    except AgentUnavailableError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
    except AgentOutputError as error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(error),
        ) from error
