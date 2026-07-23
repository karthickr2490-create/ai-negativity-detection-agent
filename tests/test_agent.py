from app.agent import NegativityDetectionAgent
from app.config import Settings


def build_agent() -> NegativityDetectionAgent:
    return NegativityDetectionAgent(
        Settings(
            ollama_host="http://localhost:11434",
            model_name="test-model",
        )
    )


def test_level_mapping_boundaries() -> None:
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
        supplied_messages=["This is unacceptable."],
        processing_time_ms=10,
    )

    assert result["level"] == "moderate"
    assert result["requires_warning"] is True
    assert result["evidence"] == ["This is unacceptable."]
