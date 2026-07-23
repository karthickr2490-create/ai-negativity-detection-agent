import pytest
from pydantic import ValidationError

from app.agent import NegativityDetectionAgent
from app.config import Settings
from app.schemas import NegativityAnalysis


def build_agent() -> NegativityDetectionAgent:
    """Create an agent instance for tests that do not call Ollama."""
    return NegativityDetectionAgent(
        Settings(
            ollama_host="http://localhost:11434",
            model_name="test-model",
        )
    )


def test_level_mapping_boundaries() -> None:
    """Verify every published score-to-level boundary."""
    from app.agent import level_from_temperature

    assert level_from_temperature(0) == "calm"
    assert level_from_temperature(19) == "calm"

    assert level_from_temperature(20) == "low"
    assert level_from_temperature(39) == "low"

    assert level_from_temperature(40) == "moderate"
    assert level_from_temperature(59) == "moderate"

    assert level_from_temperature(60) == "high"
    assert level_from_temperature(79) == "high"

    assert level_from_temperature(80) == "critical"
    assert level_from_temperature(100) == "critical"


def test_normalisation_verifies_evidence() -> None:
    """Keep only evidence copied from the supplied conversation."""
    agent = build_agent()

    result = agent._normalise(
        raw_data={
            "negative_temperature": 52,
            "emotional_state": ["frustration"],
            "evidence": [
                "This is unacceptable.",
                "This evidence was invented.",
            ],
            "explanation": "Clear dissatisfaction.",
            "confidence": 0.9,
        },
        request_id="REQ-1",
        conversation_id="CONV-1",
        warning_threshold=40,
        analysed_message_count=1,
        supplied_messages=[
            "This is unacceptable.",
        ],
        processing_time_ms=10,
    )

    assert result["negative_temperature"] == 52
    assert result["level"] == "moderate"
    assert result["is_negative"] is True
    assert result["requires_warning"] is True
    assert result["emotional_state"] == ["frustration"]
    assert result["evidence"] == [
        "This is unacceptable.",
    ]


def test_valid_calm_result_is_accepted() -> None:
    """A calm result must not contain negative emotions or evidence."""
    result = NegativityAnalysis(
        request_id="REQ-CALM-001",
        conversation_id="CONV-CALM-001",
        negative_temperature=2,
        level="calm",
        is_negative=False,
        emotional_state=[],
        evidence=[],
        explanation=(
            "The conversation is positive and fully resolved."
        ),
        confidence=0.99,
        requires_warning=False,
        warning_threshold=40,
        analysed_message_count=3,
        model_name="test-model",
        processing_time_ms=100,
    )

    assert result.negative_temperature == 2
    assert result.level == "calm"
    assert result.is_negative is False
    assert result.emotional_state == []
    assert result.evidence == []


def test_valid_negative_result_is_accepted() -> None:
    """A negative result is valid when emotion and evidence are supplied."""
    result = NegativityAnalysis(
        request_id="REQ-NEGATIVE-001",
        conversation_id="CONV-NEGATIVE-001",
        negative_temperature=52,
        level="moderate",
        is_negative=True,
        emotional_state=["frustration"],
        evidence=["This is unacceptable."],
        explanation=(
            "The customer expresses clear unresolved frustration."
        ),
        confidence=0.92,
        requires_warning=True,
        warning_threshold=40,
        analysed_message_count=1,
        model_name="test-model",
        processing_time_ms=100,
    )

    assert result.negative_temperature == 52
    assert result.level == "moderate"
    assert result.is_negative is True
    assert result.requires_warning is True


def test_inconsistent_negative_result_is_rejected() -> None:
    """
    Reject a negative score without supported emotions and evidence.

    This represents the inconsistent AI result observed during live testing.
    """
    with pytest.raises(
        ValidationError,
        match=(
            "requires at least one supported negative emotional state"
        ),
    ):
        NegativityAnalysis(
            request_id="REQ-INCONSISTENT-001",
            conversation_id="CONV-INCONSISTENT-001",
            negative_temperature=25,
            level="low",
            is_negative=True,
            emotional_state=[],
            evidence=[],
            explanation=(
                "The conversation contains mild concern."
            ),
            confidence=0.85,
            requires_warning=False,
            warning_threshold=40,
            analysed_message_count=3,
            model_name="test-model",
            processing_time_ms=100,
        )


def test_level_mismatch_is_rejected() -> None:
    """Reject a level that does not correspond to the score."""
    with pytest.raises(
        ValidationError,
        match="level does not match negative_temperature",
    ):
        NegativityAnalysis(
            request_id="REQ-LEVEL-001",
            conversation_id="CONV-LEVEL-001",
            negative_temperature=25,
            level="moderate",
            is_negative=True,
            emotional_state=["concern"],
            evidence=["I am concerned about the delivery."],
            explanation=(
                "The customer expresses mild concern."
            ),
            confidence=0.85,
            requires_warning=False,
            warning_threshold=40,
            analysed_message_count=1,
            model_name="test-model",
            processing_time_ms=100,
        )


def test_is_negative_mismatch_is_rejected() -> None:
    """Reject is_negative when it contradicts the score."""
    with pytest.raises(
        ValidationError,
        match="is_negative does not match negative_temperature",
    ):
        NegativityAnalysis(
            request_id="REQ-FLAG-001",
            conversation_id="CONV-FLAG-001",
            negative_temperature=25,
            level="low",
            is_negative=False,
            emotional_state=["concern"],
            evidence=["I am concerned about the delivery."],
            explanation=(
                "The customer expresses mild concern."
            ),
            confidence=0.85,
            requires_warning=False,
            warning_threshold=40,
            analysed_message_count=1,
            model_name="test-model",
            processing_time_ms=100,
        )


def test_warning_mismatch_is_rejected() -> None:
    """Reject requires_warning when it contradicts the threshold."""
    with pytest.raises(
        ValidationError,
        match=(
            "requires_warning does not match the score and "
            "warning_threshold"
        ),
    ):
        NegativityAnalysis(
            request_id="REQ-WARNING-001",
            conversation_id="CONV-WARNING-001",
            negative_temperature=52,
            level="moderate",
            is_negative=True,
            emotional_state=["frustration"],
            evidence=["This is unacceptable."],
            explanation=(
                "The customer expresses unresolved frustration."
            ),
            confidence=0.9,
            requires_warning=False,
            warning_threshold=40,
            analysed_message_count=1,
            model_name="test-model",
            processing_time_ms=100,
        )


def test_calm_result_with_negative_evidence_is_rejected() -> None:
    """Reject negative evidence attached to a calm score."""
    with pytest.raises(
        ValidationError,
        match=(
            "A calm score must not contain negativity evidence"
        ),
    ):
        NegativityAnalysis(
            request_id="REQ-CALM-EVIDENCE-001",
            conversation_id="CONV-CALM-EVIDENCE-001",
            negative_temperature=5,
            level="calm",
            is_negative=False,
            emotional_state=[],
            evidence=["This is unacceptable."],
            explanation=(
                "The conversation is calm and resolved."
            ),
            confidence=0.95,
            requires_warning=False,
            warning_threshold=40,
            analysed_message_count=1,
            model_name="test-model",
            processing_time_ms=100,
        )