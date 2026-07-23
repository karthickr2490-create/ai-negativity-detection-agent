from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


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
        for item in self.messages:
            if not item.speaker.strip():
                raise ValueError("speaker cannot contain only whitespace")
            if not item.message.strip():
                raise ValueError("message cannot contain only whitespace")
        return self


class NegativityAnalysis(BaseModel):
    """Public output contract returned by the detection API."""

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
    emotional_state: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(
        default_factory=list,
        description="Verified excerpts from the supplied messages.",
    )
    explanation: str
    confidence: float = Field(ge=0.0, le=1.0)
    requires_warning: bool
    warning_threshold: int = Field(ge=0, le=100)
    analysed_message_count: int = Field(ge=1)
    model_name: str
    processing_time_ms: int = Field(ge=0)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str


class ReadinessResponse(BaseModel):
    ready: bool
    model_name: str
    ollama_host: str
    detail: str


class ErrorResponse(BaseModel):
    detail: str
    request_id: str | None = None
