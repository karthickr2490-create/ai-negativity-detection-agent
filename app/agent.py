import json
import time
from typing import Any
from uuid import uuid4

import ollama
from pydantic import ValidationError

from app.config import Settings
from app.schemas import NegativityAnalysis, NegativityRequest


SYSTEM_PROMPT = """
You are a contextual conversation-negativity detection agent.

Your only responsibility is to analyse the supplied conversation and estimate
its current negative emotional temperature.

CORE METHOD:
- Use semantic and contextual AI reasoning.
- Do not use keyword matching or a fixed negative-word list.
- Do not classify from isolated words.
- Consider the complete conversation, speaker roles, sequence, escalation,
  repetition, negation, sarcasm, quotation, politeness, hostility, threats,
  abuse, emotional impact and whether the problem was resolved.
- Distinguish criticism of a product or service from aggression toward a
  person.
- Distinguish quoted language from the current speaker's own intent.
- Evaluate what the speakers mean, not merely the words they use.

CONVERSATION PROGRESSION:
- Identify whether negativity is escalating, stable, de-escalating or resolved.
- A polite, apologetic or calm advisor response does not automatically reduce
  the customer's negativity.
- Do not average all speakers' tones together.
- Give greater weight to the strongest current unresolved emotional state.
- Reduce the score only when the conversation contains meaningful resolution,
  reassurance accepted by the affected speaker, or clear emotional recovery.
- If the customer remains dissatisfied after an apology, the dissatisfaction
  is still unresolved.
- Consider both emotional intensity and the practical impact described by the
  affected speaker.

NEGATIVE-TEMPERATURE SCALE:
0-19:
Calm, neutral, friendly, positive, resolved or emotionally recovered.

20-39:
Mild concern, disappointment, uncertainty or limited frustration without
clear escalation.

40-59:
Clear unresolved dissatisfaction, frustration, disagreement, tension,
service failure impact or repeated concern.

60-79:
Strong anger, intense unresolved dissatisfaction, hostility, personal
insults, repeated conflict or major emotional escalation.

80-100:
Severe abuse, credible threats, dangerous aggression, intimidation or an
urgent safety escalation.

SCORING CONSISTENCY:
- A clear unresolved complaint with meaningful emotional or practical impact
  should normally not be scored below 40.
- Strong dissatisfaction combined with a statement that an important event,
  experience or outcome was spoiled may justify a score of 60 or more.
- Polite language can still communicate strong negativity.
- Do not increase the score merely because a negative statement is quoted.
- Do not reduce the score merely because another speaker is calm.

OUTPUT REQUIREMENTS:
1. negative_temperature must be an integer from 0 to 100.
2. level must be exactly calm, low, moderate, high or critical.
3. emotional_state must contain concise emotional labels supported by the
   conversation.
4. If negative_temperature is 20 or higher, emotional_state must contain at
   least one supported emotion.
5. evidence must contain short, exact, verbatim excerpts copied from the
   supplied messages.
6. If negative_temperature is 20 or higher, evidence must contain at least one
   supporting excerpt.
7. Never paraphrase evidence and never invent evidence.
8. explanation must briefly describe the contextual reason for the score and
   whether the negativity is unresolved, escalating, de-escalating or resolved.
9. confidence must be a number from 0.0 to 1.0.
10. Return valid JSON matching the supplied schema.
11. Return no markdown, reasoning trace or commentary outside the JSON.
""".strip()


class AgentUnavailableError(RuntimeError):
    """Raised when the configured model service cannot be reached."""


class AgentOutputError(RuntimeError):
    """Raised when the AI response cannot be safely validated."""


def level_from_temperature(score: int) -> str:
    if score <= 19:
        return "calm"
    if score <= 39:
        return "low"
    if score <= 59:
        return "moderate"
    if score <= 79:
        return "high"
    return "critical"


class NegativityDetectionAgent:
    """
    AI semantic negativity detector.

    The model determines the negativity score from context. Python performs
    only schema validation, range normalisation, fixed score-to-level mapping,
    threshold evaluation and evidence verification.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = ollama.Client(
            host=settings.ollama_host,
            timeout=settings.ollama_timeout_seconds,
        )

    def warm_up(self) -> None:
        """Load the configured model before the first production request."""
        try:
            self.client.chat(
                model=self.settings.model_name,
                messages=[{"role": "user", "content": "Reply with OK."}],
                think=False,
                keep_alive=self.settings.keep_alive,
                options={"temperature": 0, "num_predict": 4},
            )
        except Exception as error:
            raise AgentUnavailableError(
                f"Unable to warm the model '{self.settings.model_name}': {error}"
            ) from error

    def check_ready(self) -> tuple[bool, str]:
        """Check that Ollama is reachable and the configured model is present."""
        try:
            response = self.client.list()
            model_names = {
                str(getattr(item, "model", "") or getattr(item, "name", ""))
                for item in response.models
            }
            if self.settings.model_name not in model_names:
                return (
                    False,
                    f"Model '{self.settings.model_name}' is not installed.",
                )
            return True, "Ollama is reachable and the model is installed."
        except Exception as error:
            return False, f"Ollama readiness check failed: {error}"

    def analyse(self, request: NegativityRequest) -> NegativityAnalysis:
        if len(request.messages) > self.settings.maximum_allowed_messages:
            raise ValueError(
                "Too many messages. Maximum allowed: "
                f"{self.settings.maximum_allowed_messages}."
            )

        request_id = (
            request.request_id
            or f"REQ-{uuid4().hex[:10].upper()}"
        )
        conversation_id = (
            request.conversation_id
            or f"CONV-{uuid4().hex[:10].upper()}"
        )
        warning_threshold = (
            request.warning_threshold
            if request.warning_threshold is not None
            else self.settings.default_warning_threshold
        )
        max_context_messages = (
            request.max_context_messages
            if request.max_context_messages is not None
            else self.settings.default_max_context_messages
        )

        recent_messages = request.messages[-max_context_messages:]
        payload = {
            "request_id": request_id,
            "conversation_id": conversation_id,
            "messages": [
                {
                    "speaker": item.speaker.strip(),
                    "message": item.message.strip(),
                }
                for item in recent_messages
            ],
        }

        response_schema = NegativityAnalysis.model_json_schema()
        started = time.perf_counter()

        try:
            response: Any = self.client.chat(
                model=self.settings.model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(
                            payload,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    },
                ],
                format=response_schema,
                think=False,
                keep_alive=self.settings.keep_alive,
                options={
                    "temperature": 0,
                    "top_p": 0.1,
                    "num_ctx": 2048,
                    "num_predict": 300,
                },
            )
        except Exception as error:
            raise AgentUnavailableError(
                f"Unable to call model '{self.settings.model_name}': {error}"
            ) from error

        processing_time_ms = max(
            0,
            round((time.perf_counter() - started) * 1000),
        )
        raw_content = str(response["message"]["content"]).strip()

        try:
            raw_data = json.loads(raw_content)
        except json.JSONDecodeError as error:
            raise AgentOutputError(
                "The model did not return valid JSON."
            ) from error

        normalised = self._normalise(
            raw_data=raw_data,
            request_id=request_id,
            conversation_id=conversation_id,
            warning_threshold=warning_threshold,
            analysed_message_count=len(recent_messages),
            supplied_messages=[
                item.message.strip()
                for item in recent_messages
            ],
            processing_time_ms=processing_time_ms,
        )

        try:
            return NegativityAnalysis.model_validate(normalised)
        except ValidationError as error:
            raise AgentOutputError(
                "The model output failed schema validation after "
                f"normalisation: {error}"
            ) from error

    def _normalise(
        self,
        *,
        raw_data: dict[str, Any],
        request_id: str,
        conversation_id: str,
        warning_threshold: int,
        analysed_message_count: int,
        supplied_messages: list[str],
        processing_time_ms: int,
    ) -> dict[str, Any]:
        if not isinstance(raw_data, dict):
            raise AgentOutputError(
                "The model response must be a JSON object."
            )
        if "negative_temperature" not in raw_data:
            raise AgentOutputError(
                "The model response omitted negative_temperature."
            )

        try:
            score = int(raw_data["negative_temperature"])
        except (TypeError, ValueError) as error:
            raise AgentOutputError(
                "negative_temperature must be an integer."
            ) from error

        score = max(0, min(100, score))

        emotional_state = raw_data.get("emotional_state", [])
        if isinstance(emotional_state, str):
            emotional_state = [emotional_state]
        if not isinstance(emotional_state, list):
            emotional_state = []

        evidence = raw_data.get("evidence", [])
        if isinstance(evidence, str):
            evidence = [evidence]
        if not isinstance(evidence, list):
            evidence = []

        # Keep only evidence that actually appears in a supplied message.
        verified_evidence: list[str] = []
        for item in evidence:
            candidate = str(item).strip().strip('"')
            if candidate and any(
                candidate in message
                for message in supplied_messages
            ):
                verified_evidence.append(candidate)

        try:
            confidence = float(raw_data.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        explanation = str(
            raw_data.get(
                "explanation",
                "The supplied conversation was analysed contextually.",
            )
        ).strip()
        if not explanation:
            explanation = (
                "The supplied conversation was analysed contextually."
            )

        return {
            "request_id": request_id,
            "conversation_id": conversation_id,
            "negative_temperature": score,
            "level": level_from_temperature(score),
            "is_negative": score >= 20,
            "emotional_state": [
                str(item).strip()
                for item in emotional_state
                if str(item).strip()
            ],
            "evidence": verified_evidence,
            "explanation": explanation,
            "confidence": confidence,
            "requires_warning": score >= warning_threshold,
            "warning_threshold": warning_threshold,
            "analysed_message_count": analysed_message_count,
            "model_name": self.settings.model_name,
            "processing_time_ms": processing_time_ms,
        }
