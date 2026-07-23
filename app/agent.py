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

NEGATIVITY-DIRECTION RULES:
- Measure negativity only.
- Do not assign a non-zero negativity score merely because the conversation
  contains emotion, politeness, gratitude, satisfaction or confirmation.
- Positive, satisfied, thankful, friendly, neutral and clearly resolved
  conversations must normally score from 0 to 19.
- A routine question, clarification request or status enquiry is not negative
  unless the speaker expresses actual concern, disappointment, frustration,
  hostility or another supported negative state.
- Do not place positive or neutral labels such as satisfied, thankful,
  friendly, calm or neutral inside emotional_state.
- emotional_state is reserved for supported negative emotional states when
  negative_temperature is 20 or higher.
- Evidence for negativity must support actual negativity.
- Do not use gratitude, satisfaction or confirmation as evidence of
  negativity.
- If all supplied evidence is positive, neutral or resolved, the score must be
  between 0 and 19.

FINAL CONSISTENCY CHECK:
Before returning JSON, verify that all fields agree with each other.

- If the explanation says the conversation is positive, neutral, satisfied,
  friendly, resolved or contains no negativity:
  - negative_temperature must be between 0 and 19.
  - level must be calm.
  - emotional_state must be an empty list.
  - evidence must be an empty list.

- If negative_temperature is 20 or higher:
  - the explanation must identify actual supported negativity.
  - emotional_state must contain at least one negative emotional state.
  - evidence must contain at least one exact excerpt supporting negativity.

- Never return a score of 20 or higher when the explanation states that the
  conversation is entirely positive or resolved.

OUTPUT REQUIREMENTS:
1. negative_temperature must be an integer from 0 to 100.
2. level must be exactly calm, low, moderate, high or critical.
3. emotional_state must contain concise negative emotional labels supported by
   the conversation.
4. If negative_temperature is 20 or higher, emotional_state must contain at
   least one supported negative emotion.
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


REVIEW_PROMPT = """
You are the final semantic consistency reviewer for a conversation-negativity
detection system.

You will receive:
1. The original conversation.
2. A draft negativity analysis produced by another AI pass.

Review the conversation independently and correct every inconsistency in the
draft analysis.

INDEPENDENT REVIEW:
- Do not assume that the draft score is correct.
- Do not preserve the draft merely because its confidence is high.
- Base the final result on the original conversation.
- Measure actual negativity only.
- Use semantic and contextual reasoning.
- Do not use keyword matching.
- Do not classify from isolated words.

CONVERSATION INTERPRETATION:
- Consider speaker roles, progression, escalation and resolution.
- Do not average the emotional tones of different speakers.
- A calm or apologetic advisor does not automatically remove unresolved
  customer dissatisfaction.
- Reduce negativity only when resolution is accepted or emotional recovery is
  clear.
- Distinguish product or service criticism from personal hostility.
- Distinguish quoted negative language from the speaker's own intention.

POSITIVE AND NEUTRAL CONVERSATIONS:
- Do not treat politeness, gratitude, satisfaction, confirmation,
  friendliness or a successfully resolved request as negativity.
- A routine request for information is not negative unless the speaker
  expresses genuine concern, disappointment, frustration, anger, hostility or
  another supported negative emotional state.
- Positive, neutral, friendly, satisfied or resolved conversations must have:
  - negative_temperature from 0 to 19.
  - level equal to calm.
  - emotional_state equal to [].
  - evidence equal to [].
  - an explanation stating that no meaningful negativity is present.

NEGATIVE CONVERSATIONS:
- If negative_temperature is between 20 and 100:
  - emotional_state must contain actual negative emotional states.
  - evidence must contain exact excerpts supporting negativity.
  - explanation must identify the supported negativity.
- Positive and neutral emotional labels must not appear in emotional_state.
- Positive statements must never be used as evidence of negativity.
- Evidence must be copied exactly from the original conversation.
- Never invent or paraphrase evidence.

SCORING SCALE:
0-19:
Calm, neutral, friendly, positive, resolved or emotionally recovered.

20-39:
Mild concern, disappointment, uncertainty or limited frustration.

40-59:
Clear unresolved dissatisfaction, frustration, disagreement, tension,
service failure impact or repeated concern.

60-79:
Strong anger, intense unresolved dissatisfaction, hostility, insults,
repeated conflict or major escalation.

80-100:
Severe abuse, credible threats, dangerous aggression, intimidation or urgent
safety escalation.

FINAL CONSISTENCY:
- The score, level, is_negative, emotional_state, evidence and explanation
  must all agree.
- If the explanation describes the conversation as entirely positive,
  satisfied, neutral or resolved, negative_temperature must not be 20 or
  higher.
- If no genuine negative evidence exists, return a score from 0 to 19.
- Correct the draft even when it appears confident.
- Return only valid JSON matching the supplied schema.
- Return no markdown, reasoning trace or additional commentary.
""".strip()


class AgentUnavailableError(RuntimeError):
    """Raised when the configured model service cannot be reached."""


class AgentOutputError(RuntimeError):
    """Raised when the AI response cannot be safely validated."""


def level_from_temperature(score: int) -> str:
    """Convert the fixed negativity score into its published level."""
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
    Semantic AI negativity detector.

    The first AI pass performs the contextual analysis. A second AI pass
    independently reviews the result for semantic consistency.

    Python performs schema validation, score normalisation, fixed score-to-level
    mapping, warning-threshold evaluation and evidence verification.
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
                messages=[
                    {
                        "role": "user",
                        "content": "Reply with only: OK",
                    }
                ],
                think=False,
                keep_alive=self.settings.keep_alive,
                options={
                    "temperature": 0,
                    "num_predict": 4,
                },
            )
        except Exception as error:
            raise AgentUnavailableError(
                f"Unable to warm the model "
                f"'{self.settings.model_name}': {error}"
            ) from error

    def check_ready(self) -> tuple[bool, str]:
        """Check that Ollama is reachable and the configured model exists."""
        try:
            response = self.client.list()

            model_names = {
                str(
                    getattr(item, "model", "")
                    or getattr(item, "name", "")
                )
                for item in response.models
            }

            if self.settings.model_name not in model_names:
                return (
                    False,
                    f"Model '{self.settings.model_name}' is not installed.",
                )

            return (
                True,
                "Ollama is reachable and the model is installed.",
            )
        except Exception as error:
            return (
                False,
                f"Ollama readiness check failed: {error}",
            )

    def analyse(
        self,
        request: NegativityRequest,
    ) -> NegativityAnalysis:
        """Analyse a conversation and return a validated final result."""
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

        payload: dict[str, Any] = {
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

        draft_data = self._create_draft_analysis(
            payload=payload,
            response_schema=response_schema,
        )

        reviewed_data = self._review_analysis(
            payload=payload,
            draft_analysis=draft_data,
            response_schema=response_schema,
        )

        processing_time_ms = max(
            0,
            round((time.perf_counter() - started) * 1000),
        )

        normalised = self._normalise(
            raw_data=reviewed_data,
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
                "The reviewed model output failed schema validation "
                f"after normalisation: {error}"
            ) from error

    def _create_draft_analysis(
        self,
        *,
        payload: dict[str, Any],
        response_schema: dict[str, Any],
    ) -> dict[str, Any]:
        """Perform the first semantic conversation analysis."""
        try:
            response: Any = self.client.chat(
                model=self.settings.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    },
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
                    "num_ctx": 3072,
                    "num_predict": 350,
                },
            )
        except Exception as error:
            raise AgentUnavailableError(
                f"Unable to call model "
                f"'{self.settings.model_name}': {error}"
            ) from error

        raw_content = str(
            response["message"]["content"]
        ).strip()

        try:
            raw_data = json.loads(raw_content)
        except json.JSONDecodeError as error:
            raise AgentOutputError(
                "The initial model analysis did not return valid JSON."
            ) from error

        if not isinstance(raw_data, dict):
            raise AgentOutputError(
                "The initial model analysis must be a JSON object."
            )

        return raw_data

    def _review_analysis(
        self,
        *,
        payload: dict[str, Any],
        draft_analysis: dict[str, Any],
        response_schema: dict[str, Any],
    ) -> dict[str, Any]:
        """Perform an independent AI consistency review."""
        review_payload: dict[str, Any] = {
            "original_conversation": payload["messages"],
            "draft_analysis": draft_analysis,
        }

        try:
            response: Any = self.client.chat(
                model=self.settings.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": REVIEW_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            review_payload,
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
                    "num_ctx": 4096,
                    "num_predict": 350,
                },
            )
        except Exception as error:
            raise AgentUnavailableError(
                "Unable to perform the semantic consistency review: "
                f"{error}"
            ) from error

        reviewed_content = str(
            response["message"]["content"]
        ).strip()

        try:
            reviewed_data = json.loads(reviewed_content)
        except json.JSONDecodeError as error:
            raise AgentOutputError(
                "The semantic reviewer did not return valid JSON."
            ) from error

        if not isinstance(reviewed_data, dict):
            raise AgentOutputError(
                "The semantic reviewer response must be a JSON object."
            )

        return reviewed_data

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
        """
        Validate and normalise the final reviewed AI response.

        This method does not perform semantic classification. It validates
        structure, limits numeric ranges and verifies supplied evidence.
        """
        if not isinstance(raw_data, dict):
            raise AgentOutputError(
                "The reviewed model response must be a JSON object."
            )

        if "negative_temperature" not in raw_data:
            raise AgentOutputError(
                "The reviewed model response omitted "
                "negative_temperature."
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

        normalised_emotional_state: list[str] = []

        for item in emotional_state:
            candidate = str(item).strip()

            if (
                candidate
                and candidate not in normalised_emotional_state
            ):
                normalised_emotional_state.append(candidate)

        evidence = raw_data.get("evidence", [])

        if isinstance(evidence, str):
            evidence = [evidence]

        if not isinstance(evidence, list):
            evidence = []

        # Keep only exact excerpts that appear in the supplied messages.
        verified_evidence: list[str] = []

        for item in evidence:
            candidate = str(item).strip().strip('"')

            if not candidate:
                continue

            appears_in_conversation = any(
                candidate in message
                for message in supplied_messages
            )

            if (
                appears_in_conversation
                and candidate not in verified_evidence
            ):
                verified_evidence.append(candidate)

        try:
            confidence = float(
                raw_data.get("confidence", 0.0)
            )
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
            "emotional_state": normalised_emotional_state,
            "evidence": verified_evidence,
            "explanation": explanation,
            "confidence": confidence,
            "requires_warning": score >= warning_threshold,
            "warning_threshold": warning_threshold,
            "analysed_message_count": analysed_message_count,
            "model_name": self.settings.model_name,
            "processing_time_ms": processing_time_ms,
        }