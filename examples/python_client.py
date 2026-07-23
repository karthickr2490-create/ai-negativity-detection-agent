import os

import httpx


API_URL = os.getenv(
    "NEGATIVITY_AGENT_URL",
    "http://localhost:8000/v1/analyze",
)
API_KEY = os.getenv("NEGATIVITY_AGENT_API_KEY")

payload = {
    "conversation_id": "CONV-CLIENT-001",
    "messages": [
        {
            "speaker": "Customer",
            "message": "I have already explained this three times.",
        },
        {
            "speaker": "Advisor",
            "message": "I understand. Let me review the previous records.",
        },
        {
            "speaker": "Customer",
            "message": "This is completely unacceptable.",
        },
    ],
    "warning_threshold": 40,
}

headers = {}
if API_KEY:
    headers["X-API-Key"] = API_KEY

response = httpx.post(
    API_URL,
    json=payload,
    headers=headers,
    timeout=180,
)
response.raise_for_status()
print(response.json())
