from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


JobStatus = Literal[
    "queued",
    "running",
    "completed",
    "failed",
]


class ConversationMessage(BaseModel):
    """One message in a conversation."""

    model_config = ConfigDict(extra="forbid")

    speaker: str = Field(
        min_length=1,
        max_length=100,
        description="Speaker name or role, such as Customer or Advisor.",
        examples=["Customer"],
    )
    message: str = Field(
        min_length=1,
        max_length=10_000,
        description="Exact message text.",
        examples=["This service is completely unacceptable."],
    )


class NegativityRequest(BaseModel):
    """Public input contract for the detection API."""

    model_config = ConfigDict(extra="forbid")

    request_id: str | None = Field(
        default=None,
        max_length=100,
        description="Optional caller-generated request identifier.",
        examples=["REQ-1001"],
    )
    conversation_id: str | None = Field(
        default=None,
        max_length=100,
        description="Optional conversation identifier.",
        examples=["CONV-1001"],
    )
    messages: list[ConversationMessage] = Field(
        min_length=1,
        description="Conversation messages in chronological order.",
    )
    warning_threshold: int | None = Field(
        default=None,
        ge=0,
        le=100,
        description=(
            "Optional score at or above which requires_warning is true. "
            "The server default is used when omitted."
        ),
        examples=[40],
    )
    max_context_messages: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description=(
            "Optional number of recent messages supplied to the AI model. "
            "The server default is used when omitted."
        ),
        examples=[8],
    )

    @model_validator(mode="after")
    def reject_blank_values(self) -> "NegativityRequest":
        """Reject speaker names and messages containing only whitespace."""
        for item in self.messages:
            if not item.speaker.strip():
                raise ValueError(
                    "speaker cannot contain only whitespace"
                )

            if not item.message.strip():
                raise ValueError(
                    "message cannot contain only whitespace"
                )

        return self


class NegativityAnalysis(BaseModel):
    """Completed and structurally consistent negativity-analysis result."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    conversation_id: str

    negative_temperature: int = Field(
        ge=0,
        le=100,
        description="Contextual negativity intensity from 0 to 100.",
    )
    level: Literal[
        "calm",
        "low",
        "moderate",
        "high",
        "critical",
    ]
    is_negative: bool
    emotional_state: list[str] = Field(
        default_factory=list,
        description=(
            "Negative emotional states supported by the conversation."
        ),
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="Verified excerpts from the supplied messages.",
    )
    explanation: str
    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )
    requires_warning: bool
    warning_threshold: int = Field(
        ge=0,
        le=100,
    )
    analysed_message_count: int = Field(ge=1)
    model_name: str
    processing_time_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_analysis_consistency(
        self,
    ) -> "NegativityAnalysis":
        """
        Reject contradictory completed AI results.

        This validator checks structural consistency between fields. It does
        not analyse conversation language, classify sentiment or use keyword
        matching.
        """
        score = self.negative_temperature

        if score <= 19:
            expected_level = "calm"
        elif score <= 39:
            expected_level = "low"
        elif score <= 59:
            expected_level = "moderate"
        elif score <= 79:
            expected_level = "high"
        else:
            expected_level = "critical"

        if self.level != expected_level:
            raise ValueError(
                "level does not match negative_temperature"
            )

        expected_is_negative = score >= 20

        if self.is_negative != expected_is_negative:
            raise ValueError(
                "is_negative does not match negative_temperature"
            )

        expected_warning = score >= self.warning_threshold

        if self.requires_warning != expected_warning:
            raise ValueError(
                "requires_warning does not match the score and "
                "warning_threshold"
            )

        if score >= 20:
            if not self.emotional_state:
                raise ValueError(
                    "A negative score requires at least one supported "
                    "negative emotional state."
                )

            if not self.evidence:
                raise ValueError(
                    "A negative score requires at least one verified "
                    "evidence excerpt."
                )

        else:
            if self.emotional_state:
                raise ValueError(
                    "A calm score must not contain negative emotional "
                    "states."
                )

            if self.evidence:
                raise ValueError(
                    "A calm score must not contain negativity evidence."
                )

        return self


class JobSubmissionResponse(BaseModel):
    """
    Response returned immediately after an analysis job is accepted.

    HTTP status: 202 Accepted.
    """

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(
        description="Server-generated analysis job identifier.",
        examples=["JOB-A1B2C3D4E5F6"],
    )
    status: Literal["queued"] = Field(
        description="Initial state of the submitted analysis job.",
    )
    submitted_at: datetime
    status_url: str = Field(
        description="Relative URL used to check the job status.",
        examples=["/v1/jobs/JOB-A1B2C3D4E5F6"],
    )
    result_url: str = Field(
        description="Relative URL used to retrieve the completed result.",
        examples=["/v1/jobs/JOB-A1B2C3D4E5F6/result"],
    )
    detail: str = Field(
        default=(
            "Analysis job accepted. Poll status_url until the job "
            "is completed or failed."
        )
    )


class JobStatusResponse(BaseModel):
    """Current state and metadata for an asynchronous analysis job."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: JobStatus

    request_id: str | None = None
    conversation_id: str | None = None

    submitted_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None

    result_available: bool = Field(
        description=(
            "True only when the job completed and its result is ready."
        )
    )
    status_url: str
    result_url: str

    error: str | None = Field(
        default=None,
        description=(
            "Failure detail when status is failed; otherwise null."
        ),
    )


class JobResultResponse(BaseModel):
    """Completed result returned by the job-result endpoint."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: Literal["completed"]
    completed_at: datetime
    result: NegativityAnalysis


class HealthResponse(BaseModel):
    """Liveness response for the FastAPI service."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    service: str
    version: str


class ReadinessResponse(BaseModel):
    """Readiness response for Ollama and the configured model."""

    model_config = ConfigDict(extra="forbid")

    ready: bool
    model_name: str
    ollama_host: str
    detail: str


class ErrorResponse(BaseModel):
    """Standard public API error response."""

    model_config = ConfigDict(extra="forbid")

    detail: str
    request_id: str | None = None